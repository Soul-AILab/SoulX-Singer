"""One isolated local SVS profile. Never use the finished phrase cache or retry on another device."""

import os
from pathlib import Path
from statistics import median
import sys
from threading import Event, Thread
import time


def peak_rss():
    if sys.platform == "win32":
        import psutil

        return round(psutil.Process().memory_info().peak_wset / 2**20)
    import resource

    size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(size / (2**20 if sys.platform == "darwin" else 1024))


def measure(engine, job, progress):
    import torch
    import soundfile as sf
    import numpy as np

    device = job["device"]
    out = Path(job["output"])
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    stop = Event()
    samples = [0]
    monitor = None
    recommended = 0
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，请检查驱动与推理环境")
        torch.cuda.reset_peak_memory_stats()
        sync = torch.cuda.synchronize
    elif device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Apple GPU 不可用")
        sync = torch.mps.synchronize
        recommended = round(torch.mps.recommended_max_memory() / 2**20)

        def sample():
            while not stop.wait(0.02):
                samples[0] = max(samples[0], torch.mps.driver_allocated_memory())

        monitor = Thread(target=sample, daemon=True)
        monitor.start()
    elif device == "cpu":
        sync = lambda: None
    else:
        raise ValueError("评测需要明确的本机设备")

    times = []
    try:
        for index in range(4):
            progress(stage=f"热推理 {index}/3" if index else "首次加载与合成")
            engine.cache.clear()
            torch.manual_seed(134)
            sync()
            start = time.monotonic()
            # Direct render deliberately bypasses automatic CPU and FP32 recovery.
            result = engine.render(job, out)
            sync()
            times.append(round(time.monotonic() - start, 4))
            if device == "mps":
                samples[0] = max(samples[0], torch.mps.driver_allocated_memory())
            diag = result["diagnostics"]
            if not index:
                load = round(diag["load"], 3)
            if (
                result["cache_hits"]
                or diag["device"] != device
                or diag["fp16"] != (device == "cuda" and diag["meanflow"])
                or diag["batched"]
                or diag["mps_fp16"]
                or (index and not diag["warm"])
            ):
                raise RuntimeError("推理模式或缓存状态异常")
            audio, rate = sf.read(result["audio"], dtype="float32")
            seconds = len(audio) / rate
            rms = float(np.sqrt(np.mean(audio**2)))
            voiced = np.asarray(result["f0"])
            if (
                not np.isfinite(audio).all()
                or rms < 0.001
                or abs(seconds - job["segments"][-1]["time"][1] / 1000) > 0.02
                or np.mean((voiced > 50) & (voiced < 1100)) < 0.2
            ):
                raise RuntimeError("输出静音、时长或音高异常")
    finally:
        stop.set()
        if monitor:
            monitor.join()
    reserved = torch.cuda.max_memory_reserved() if device == "cuda" else samples[0]
    return dict(
        cold=times[0],
        load=load,
        runs=times[1:],
        warm=median(times[1:]),
        rss=peak_rss(),
        gpu=round(reserved / 2**20),
        recommended=recommended,
        duration=seconds,
        rms=round(rms, 5),
        precision="fp16" if diag["fp16"] else "fp32",
        torch_version=str(torch.__version__),
    )
