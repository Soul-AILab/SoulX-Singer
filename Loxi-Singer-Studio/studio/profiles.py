"""Local singer policies. Memory units are MiB; these estimates cover the short benchmark only."""

from dataclasses import dataclass
from pathlib import Path
import math

from .models import inference_python, meanflow, model_files
from .i18n import tr


@dataclass(frozen=True)
class Profile:
    key: str
    device: str
    label: str
    vram: int = 0

    def settings(self):
        return dict(device=self.device, mps_fp16=self.key == "mixed")

    def job(self):
        return self.settings()


AUTO = Profile("auto", "auto", tr("自动推荐"))
OPTIONS = [
    Profile("standard", "cuda", tr("CUDA · FP16 标准"), 3328),
    Profile("full", "cuda", tr("CUDA · FP32 标准"), 5120),
    Profile("single", "mps", tr("Apple GPU · FP32 标准")),
    Profile("mixed", "mps", tr("Apple GPU · FP16 混合精度")),
    Profile("cpu", "cpu", "CPU · FP32"),
]
BY_KEY = {p.key: p for p in OPTIONS}


def migrate(settings):
    # Old profiles and speed measurements must never reactivate lossy paths.
    for key in ("cpu_int8", "int8", "weight_int8", "retry_weight_int8", "accelerated", "cache_dit"):
        settings.pop(key, None)
    report = settings.get("benchmark")
    if isinstance(report, dict):
        identity = report.get("identity")
        if not isinstance(identity, list) or identity[:1] != [POLICY_VERSION]:
            settings.pop("benchmark", None)


POLICY_VERSION = 4


def cuda_profile(settings):
    return BY_KEY["standard" if meanflow("svs", settings.get("paths", {})) else "full"]


def display(profile, hw):
    return profile.label.replace("CUDA", "AMD ROCm") if hw.get("rocm") else profile.label


def supported(profile, hw, settings):
    if profile.device == "cuda":
        return profile == cuda_profile(settings)
    return profile.key != "mixed" or any(
        meanflow(kind, settings.get("paths", {})) for kind in ("svs", "svc")
    )


def manual(settings):
    device = settings.get("device", "auto")
    if device == "cuda":
        return cuda_profile(settings)
    if device == "mps":
        if settings.get("mps_fp16") and supported(BY_KEY["mixed"], {}, settings):
            return BY_KEY["mixed"]
        return BY_KEY["single"]
    if device == "cpu":
        return BY_KEY["cpu"]
    return AUTO


def identity(hw, settings):
    # Don't tie a benchmark to free memory, which varies between runs.
    parts = [
        POLICY_VERSION,
        hw.get("backend"),
        hw.get("chip"),
        hw.get("memory"),
        hw.get("total"),
        hw.get("driver"),
    ]
    paths = [inference_python(settings)]
    for kind in ("svs", "pitch"):
        try:
            paths.extend(model_files(kind, settings.get("paths", {})))
        except (OSError, ValueError):
            paths.append("")
    for path in paths:
        try:
            stat = Path(path).stat() if path else None
            parts.append([path, stat.st_size, stat.st_mtime_ns] if stat else None)
        except OSError:
            parts.append(None)
    return parts


def needs(profile, row=None):
    # Leave room for CUDA context, other libraries, and allocator variation.
    if row and profile.device == "cuda":
        return max(0, row["gpu"]) + max(1024, math.ceil(row["gpu"] * 0.25))
    if profile.device == "cuda":
        return profile.vram
    # MPS and process memory share physical pages. Do not sum them.
    if row:
        return max(row["rss"], row["gpu"]) + 768
    return 7168


def blocked(hw, profile, row=None):
    if profile.device not in ("cpu", hw.get("backend")):
        return tr("本机设备不可用")
    if profile.device == "cuda":
        if hw.get("free") is not None and hw["free"] < needs(profile, row):
            return tr("可用显存不足")
        if hw.get("available") is not None and hw["available"] < (
            row["rss"] + 512 if row else 7168
        ):
            return tr("可用内存不足")
    elif hw.get("available") is not None and hw["available"] < needs(profile, row):
        return tr("可用内存不足")
    if (
        profile.device == "mps"
        and row
        and row.get("recommended")
        and row["gpu"] > row["recommended"] * 0.9
    ):
        return tr("接近 Metal 建议上限")
    return ""


def valid(row):
    return (
        isinstance(row, dict)
        and all(
            type(row.get(k)) in (int, float) and math.isfinite(row[k]) and row[k] >= 0
            for k in ("warm", "rss", "gpu", "recommended")
        )
        and row["warm"] > 0
        and row["rss"] > 0
        and isinstance(row.get("runs"), list)
        and len(row["runs"]) == 3
        and all(
            type(t) in (int, float) and math.isfinite(t) and t > 0 for t in row["runs"]
        )
        and all(
            type(row.get(k)) in (int, float) and math.isfinite(row[k]) and row[k] >= 0
            for k in ("cold", "load")
        )
    )


def recommend(hw, rows):
    eligible = [
        (p, r)
        for p in OPTIONS
        if p.key != "mixed" and valid(r := rows.get(p.key))
        and (p.device == "cpu" or r["gpu"])
        and not blocked(hw, p, r)
    ]
    if not eligible:
        return None
    best = min(r["warm"] for _, r in eligible)
    # Small timing differences can be noise. Prefer the lighter option within 8%.
    close = [(p, r) for p, r in eligible if r["warm"] <= best * 1.08]
    return min(
        close, key=lambda pair: (pair[1]["gpu"] or pair[1]["rss"], pair[1]["warm"])
    )[0]


def resolve(hw, settings):
    chosen = manual(settings)
    if chosen != AUTO:
        return chosen, "手动"
    if not hw:
        return AUTO, "检测中"
    report = settings.get("benchmark")
    if isinstance(report, dict) and report.get("identity") == identity(hw, settings):
        rows = report.get("rows", {})
        if isinstance(rows, dict):
            rows = {k: v for k, v in rows.items()
                    if k in BY_KEY and supported(BY_KEY[k], hw, settings)}
            winner = recommend(hw, rows)
            if winner:
                return winner, "实测"
            # Do not send a job to a GPU when even its measured short phrase
            # no longer fits. CPU fallback is an estimate, not a tested result.
            if hw.get("backend") in ("cuda", "mps") and any(
                valid(rows.get(p.key)) for p in OPTIONS if p.device == hw["backend"]
            ):
                return BY_KEY["cpu"], "余量不足"
    if hw.get("backend") == "cuda":
        gpu = cuda_profile(settings)
        if (hw.get("free") or 0) >= gpu.vram:
            return gpu, "估算"
        return BY_KEY["cpu"], "显存紧张"
    if hw.get("backend") == "mps":
        return BY_KEY["single"], "估算"
    return BY_KEY["cpu"], "估算"


def mps_mixed(settings, kind):
    return bool(settings.get("device") == "mps" and settings.get("mps_fp16")
                and meanflow(kind, settings.get("paths", {})))


def svs_options(hw, settings):
    profile, _ = resolve(hw, settings)
    options = profile.job()
    options["mps_fp16"] = mps_mixed(settings, "svs")
    # Preserve the worker's auto detection / OOM fallback unless choosing CPU deliberately.
    if manual(settings) == AUTO and profile.device != "cpu":
        options["device"] = "auto"
    return options
