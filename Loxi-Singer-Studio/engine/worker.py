"""JSON-lines worker. Stdout carries only protocol events, stderr is the job log."""

import contextlib
import gc
import hashlib
import json
import os
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from .flow_options import model_options
else:
    from flow_options import model_options

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
protocol = sys.stdout

# Give the diffusion model and vocoder 12 mel frames of silence before singing.
# The lead-in is private to inference; the score and its exported timing stay exact.
LEAD_FRAMES = 12
HOP = 480
RATE = 24000


def singing_target(part):
    target = dict(part)
    for key, value in (
        ("text", "<SP>"),
        ("phoneme", "<SP>"),
        ("duration", str(LEAD_FRAMES * HOP / RATE)),
        ("note_pitch", "0"),
        ("note_type", "1"),
    ):
        target[key] = value + " " + part[key]
    if part.get("f0"):
        lead = " ".join(["0.0"] * LEAD_FRAMES)
        target["f0"] = lead + " " + part["f0"]
    else:
        target.pop("f0", None)
    return target


def place_phrase(samples, raw, begin, end):
    import numpy as np

    phrase = raw[LEAD_FRAMES * HOP : LEAD_FRAMES * HOP + end - begin]
    dest = samples[begin : begin + len(phrase)]
    dest[:] = phrase
    # Smooth only the cut edges, including when a score ends within a model frame.
    edge = min(round(0.005 * RATE), len(dest) // 2)
    if edge:
        ramp = np.sin(np.linspace(0, np.pi / 2, edge)) ** 2
        dest[:edge] *= ramp
        dest[-edge:] *= ramp[::-1]


def event(**data):
    print(json.dumps(data, ensure_ascii=True), file=protocol, flush=True)


def device_for(name):
    import torch

    if name == "auto":
        return (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    if name not in ("cpu", "cuda", "mps"):
        raise ValueError("未知计算设备")
    return name


class Engine:
    def __init__(self):
        self.models = {}
        self.resident = False
        self.warm_group = None
        self.cache = OrderedDict()
        self.prompts = OrderedDict()
        self.pitch_analyzer = None
        self.mps_fp16_failed = set()

    def unload(self):
        import torch

        self.models.clear()
        self.cache.clear()
        self.prompts.clear()
        self.pitch_analyzer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def component(self, j, kind):
        from stages import load_asr, load_pitch, load_separator, load_rosvot, load_english

        paths = list(j["models"][kind])
        if kind == "svc":
            paths.extend(j["models"]["whisper"])
        key = (
            j["device"], kind in ("svs", "svc") and j.get("mps_fp16", False),
            tuple((p, Path(p).stat().st_mtime_ns) for p in paths),
        )
        existing = self.models.get(kind)
        if existing and existing[0] == key:
            return existing[1]
        if not (self.resident or self.warm_group) and self.models:
            self.unload()
        if kind in self.models:
            del self.models[kind]
            if kind == "svs":
                self.cache.clear()
                self.prompts.clear()
        if kind in ("svs", "svc"):
            event(stage="初始化歌声模型 · " + kind.upper(), loading="dependencies")
            value = self.build_singer(j, kind)
        else:
            event(stage="加载模型 · " + kind, loading=kind)
            value = {
                "asr": load_asr, "pitch": load_pitch, "separate": load_separator,
                "rosvot": load_rosvot, "parakeet": load_english,
            }[kind](j)
        if self.resident or self.warm_group or kind in ("svs", "svc"):
            self.models[kind] = (key, value)
        event(loaded=kind)
        return value

    def build_singer(self, j, kind):
        if kind == "svc":
            from cli import inference_svc as module
        else:
            from cli import inference as module
        from soulxsinger.utils.file_utils import load_config

        if kind == "svc":
            os.environ["SOULX_WHISPER_MODEL"] = str(
                Path(j["models"]["whisper"][0]).parent
            )
        self.config = load_config(str(ROOT / "soulxsinger/config/soulxsinger.yaml"))
        def progress(phase):
            label = "读取模型权重…" if phase == "weights" else "正在将模型加载到计算设备…"
            event(stage=label, loading=phase)

        model = module.build_model(
            j["models"][kind][0],
            self.config,
            j["device"],
            j["device"] == "cuda", progress=progress,
        )
        if self.resident and kind == "svc":
            # WhisperEncoder wraps a module without registering it as an SVC child.
            model.whisper_encoder.model.to(j["device"]).eval()
        return model

    def preload(self, j):
        import torch

        if not self.resident or j["device"] != "cuda":
            raise ValueError("全模型常驻需要 CUDA")
        modules = {}
        for kind in ("svs", "svc", "pitch", "asr", "rosvot", "parakeet", "separate"):
            if kind not in j["models"]:
                continue
            item = self.component(j, kind)
            if kind == "svc":
                modules["whisper"] = item.whisper_encoder.model
            if kind == "pitch":
                item = item.model.model
            elif kind == "asr":
                item = item.model
            elif kind == "separate":
                item = item[1]
            modules[kind] = item
        for kind, module in modules.items():
            if {p.device.type for p in module.parameters()} != {"cuda"}:
                raise RuntimeError(kind + " 未完整加载到 CUDA")
        report = dict(
            resident_models=list(modules),
            pid=os.getpid(),
            allocated_mib=round(torch.cuda.memory_allocated() / 2**20),
        )
        print("CUDA resident ready:", json.dumps(report), file=sys.stderr, flush=True)
        return report

    def render(self, j, out):
        import numpy as np
        import torch
        import soundfile as sf
        from stages import extract_f0_50hz
        from soulxsinger.utils.data_processor import DataProcessor

        started = time.monotonic()
        previous = self.models.get("svs")
        previous_id = id(previous[1]) if previous else None
        del previous
        model = self.component(j, "svs")
        mixed = bool(j.get("mps_fp16") and model.meanflow and j["device"] == "mps")
        options = model_options(j, model)
        n_steps, cfg = options["steps"], options["cfg"]
        loaded = time.monotonic()
        event(stage=f'{j["device"].upper()} · 准备参考音色')
        dp = DataProcessor(
            480,
            24000,
            str(ROOT / "soulxsinger/utils/phoneme/phone_set.json"),
            j["device"],
        )
        audio = Path(j["reference"])
        annotations = Path(j["annotation"]).read_bytes()
        signature = hashlib.sha256(annotations).hexdigest() + (
            j.get("reference_digest") or str((j["reference"], audio.stat().st_mtime_ns))
        )
        parts = j["segments"]
        mode = j.get("control")
        if mode not in (None, "score", "melody"):
            raise ValueError("未知的音高合成模式")
        if mode == "melody" and not all(part.get("f0") for part in parts):
            raise ValueError("旋律控制需要每个乐句的 F0")
        need_melody = mode != "score" and any(bool(p.get("f0")) for p in parts)
        pitch_entry = self.models.get("pitch")
        pitch_ext = pitch_entry[1] if pitch_entry else None
        if pitch_ext is None and j["models"].get("pitch"):
            from stages import load_pitch

            weights = Path(j["models"]["pitch"][0])
            pitch_key = (j["device"], weights, weights.stat().st_mtime_ns)
            if self.pitch_analyzer is None or self.pitch_analyzer[0] != pitch_key:
                self.pitch_analyzer = (pitch_key, load_pitch(j))
            pitch_ext = self.pitch_analyzer[1]

        prompt_key = (j["device"], signature, need_melody)
        if prompt_key in self.prompts:
            prompt = self.prompts[prompt_key]
            self.prompts.move_to_end(prompt_key)
        else:
            ref = dict(json.loads(annotations)[0])
            # The prompt waveform must start with the annotated segment.
            start = ref.get("time", [0])[0]
            prompt_audio = audio
            if start:
                wav, sr = sf.read(audio, dtype="float32", always_2d=True)
                prompt_audio = out / "prompt_segment.wav"
                sf.write(prompt_audio, wav[round(start * sr / 1000) :], sr)
            if not need_melody:
                ref.pop("f0", None)
            if need_melody and not ref.get("f0"):
                f0_ref = extract_f0_50hz(prompt_audio, extractor=pitch_ext)
                ref["f0"] = " ".join(f"{float(v):.1f}" for v in f0_ref)
            prompt = dp.process(ref, str(prompt_audio))
            with torch.inference_mode():
                prompt["mel"] = model.mel(prompt["waveform"].float())
                mel_len = prompt["mel"].shape[1]
            prompt["mel2note"] = prompt["mel2note"][:, :mel_len]
            prompt["waveform"] = prompt["waveform"][:, : mel_len * HOP]
            if prompt.get("f0") is not None:
                f0_t = prompt["f0"]
                if f0_t.shape[1] < mel_len:
                    f0_t = torch.nn.functional.pad(f0_t, (0, mel_len - f0_t.shape[1]))
                prompt["f0"] = f0_t[:, :mel_len]
            self.prompts[prompt_key] = prompt
            if len(self.prompts) > 16:
                self.prompts.popitem(last=False)

        duration_ms = max(parts[-1]["time"][1], j.get("duration_ms", 0))
        samples = np.zeros(round(duration_ms * 24), dtype=np.float32)
        prepared = time.monotonic()
        hits = 0
        for i, part in enumerate(parts):
            event(stage=f"合成乐句 {i + 1} / {len(parts)}")
            control = mode or ("melody" if part.get("f0") else "score")
            key = (
                signature
                + f":{n_steps}:{cfg}:{control}:"
                + json.dumps(
                    {k: v for k, v in part.items() if k != "time"}, sort_keys=True
                )
            )
            if key in self.cache:
                y = self.cache[key]
                hits += 1
            else:
                target_meta = singing_target(part)
                if control == "melody":
                    # Match target F0 frame count to mel2note so trailing frames are never clipped.
                    base_target = dp.process(
                        {k: v for k, v in target_meta.items() if k != "f0"}
                    )
                    expected = base_target["mel2note"].shape[1]
                    vals = [float(x) for x in target_meta["f0"].split()]
                    if len(vals) < expected:
                        vals.extend([0.0] * (expected - len(vals)))
                    base_target["f0"] = (
                        torch.tensor(vals[:expected], dtype=torch.float32, device=j["device"])
                        .unsqueeze(0)
                    )
                    target_item = base_target
                else:
                    target_item = dp.process(target_meta)
                with torch.inference_mode():
                    y = (
                        model.infer(
                            dict(prompt=prompt, target=target_item),
                            auto_shift=False,
                            control=control,
                            use_fp16=model.use_fp16,
                            mps_fp16=mixed,
                            n_steps=n_steps,
                            cfg=cfg,
                        )
                        .squeeze()
                        .float()
                        .cpu()
                        .numpy()
                    )
                if not np.isfinite(y).all():
                    if mixed:
                        raise RuntimeError("MPS FP16 returned non-finite audio")
                    raise ValueError("合成结果包含无效采样，请切换标准模式重试")
                self.cache[key] = y
                if len(self.cache) > 64:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(key)
            begin, end = (round(t * 24) for t in part["time"])
            place_phrase(samples, y, begin, end)
        peak = np.max(np.abs(samples), initial=0)
        if peak > 1:
            samples *= 0.99 / peak
        sf.write(out / "vocal.wav", samples, 24000)
        rendered = time.monotonic()
        event(stage="提取实唱音高")
        f0_out = extract_f0_50hz(samples, sr=24000, extractor=pitch_ext)
        return dict(
            audio=str(out / "vocal.wav"),
            cache_hits=hits,
            diagnostics=dict(
                device=j["device"], fp16=model.use_fp16, warm=previous_id == id(model), steps=n_steps, cfg=cfg,
                load=loaded-started, prepare=prepared-loaded,
                synthesis=rendered-prepared, pitch=time.monotonic()-rendered,
                audio_seconds=len(samples)/RATE, phrases=len(parts),
                meanflow=getattr(model, "meanflow", False),
                batched=bool(model.cfm_decoder.cfg_batch and cfg > 0),
                mps_fp16=mixed,
                precision_fallback=j.get("precision_fallback", False),
            ),
            f0=[round(float(v), 1) for v in f0_out],
        )

    def run(self, j):
        if "torch" not in sys.modules:
            event(stage="正在初始化推理环境…", loading="torch")
        import torch

        torch.set_num_threads(min(6, os.cpu_count() or 1))
        # Old clients can still send retired options, including to benchmarks
        # and preload jobs. Ignore them before selecting or caching a model.
        j = dict(j, accelerated=False, int8=False, weight_int8=False, retry_weight_int8=False)
        if j["kind"] == "benchmark":
            from measure import measure
            return measure(self, j, event)
        requested = j.get("device", "auto")
        j = dict(j, device=device_for(requested))
        resident = bool(j.get("resident_models") and j["device"] == "cuda")
        # Keep one operation's components together. Explicit CUDA preload is separate.
        group = (j["kind"], tuple(sorted(j["models"])), j["device"]) if (
            j.get("keep_current") and not resident
        ) else None
        if self.resident != resident or self.warm_group != group:
            self.warm_group = group
            self.unload()
            self.resident = resident
        if j["kind"] == "preload":
            return self.preload(j)
        if self.resident and (j["models"].keys() - {"whisper"} - self.models.keys()):
            self.preload(j)
        out = Path(j["output"])
        out.mkdir(exist_ok=True, parents=True)
        kind = j["kind"]
        warm = self.resident or self.warm_group
        if kind != "svs" and not warm:
            self.unload()
        if kind in ("svs", "svc"):
            def run_singer(job):
                if kind == "svs":
                    return self.render(job, out)
                return self.convert(job, out, warm and job["device"] == j["device"])

            mixed = bool(requested == j["device"] == "mps" and j.get("mps_fp16")
                         and j.get("meanflow", True))
            j["mps_fp16"] = mixed and kind not in self.mps_fp16_failed
            j["precision_fallback"] = mixed and kind in self.mps_fp16_failed
            try:
                return run_singer(j)
            except (RuntimeError, AttributeError, TypeError) as exc:
                if j["mps_fp16"]:
                    print(f"{kind} MPS FP16 retry: {exc}", file=sys.stderr, flush=True)
                    self.mps_fp16_failed.add(kind)
                elif not (requested == "auto" and j["device"] == "cuda"
                          and not self.resident and isinstance(exc, torch.cuda.OutOfMemoryError)):
                    raise
            # Release the failed pass before retrying the entire take, including
            # any completed phrases or windows. Never mix cached FP16/FP32 takes.
            self.unload()
            if j["mps_fp16"]:
                event(stage="Apple GPU 半精度不可用，改用 FP32 标准模式")
                return run_singer(dict(j, mps_fp16=False, precision_fallback=True))
            event(stage="显存不足，改用 CPU 合成" if kind == "svs" else "显存不足，改用 CPU 换声")
            return dict(run_singer(dict(j, device="cpu")), fallback_device="cpu")
        if kind == "separate":
            from stages import separate

            return separate(j, out, self.component(j, "separate") if warm else None)
        if kind == "transcribe":
            from stages import transcribe

            return transcribe(
                j,
                out,
                self.component(j, "pitch") if warm else None,
                self.component(j, "parakeet" if j.get("language") == "en" else "asr")
                if warm else None,
                self.component(j, "rosvot") if warm else None,
            )
        raise ValueError("未知任务")

    def convert(self, j, out, warm):
        from stages import pitch_analysis
        from cli.inference_svc import process

        paths = pitch_analysis(
            j,
            [j["reference"], j["source"]],
            out,
            self.component(j, "pitch") if warm else None,
        )
        model = self.component(j, "svc")
        options = model_options(j, model)
        event(stage="SVC · 转换音色")
        args = SimpleNamespace(
            prompt_wav_path=j["reference"],
            target_wav_path=j["source"],
            prompt_f0_path=paths[0],
            target_f0_path=paths[1],
            device=j["device"],
            save_dir=str(out),
            auto_shift=False,
            pitch_shift=j.get("shift", 0),
            n_steps=options["steps"],
            cfg=options["cfg"],
            use_fp16=model.use_fp16,
            mps_fp16=bool(j.get("mps_fp16") and model.meanflow and j["device"] == "mps"),
        )
        process(args, self.config, model)
        return dict(audio=str(out / "generated.wav"), device=j["device"], mps_fp16=args.mps_fp16,
                    precision_fallback=j.get("precision_fallback", False))


def main():
    engine = Engine()
    for line in sys.stdin:
        start = time.monotonic()
        job = {}
        try:
            with contextlib.redirect_stdout(sys.stderr):
                job = json.loads(line)
                result = engine.run(job)
            event(result=result, seconds=round(time.monotonic() - start, 3))
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            tb = exc.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            event(error=str(exc) or type(exc).__name__, error_type=type(exc).__name__,
                  location=f"{tb.tb_frame.f_globals.get('__name__', 'unknown')}:{tb.tb_lineno}")
            with contextlib.redirect_stdout(sys.stderr):
                if not engine.resident or job.get("kind") == "preload":
                    engine.unload()


if __name__ == "__main__":
    main()
