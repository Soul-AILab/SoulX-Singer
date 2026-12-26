"""Child-only environment shared by validation, weight checks and inference."""
import os

from . import models
from .i18n import tr


# Keep the existing Studio JIT cache. Create the Hub directory before importing
# Transformers so it never attempts migration of another application's cache.
_FOLDERS = {
    "numba-cache": ("NUMBA_CACHE_DIR",),
    "cache/hf": ("HF_HOME",),
    "cache/hf/hub": ("HF_HUB_CACHE",),
    "cache/hf/modules": ("HF_MODULES_CACHE",),
    "cache/torch": ("TORCH_HOME",),
    "cache/inductor": ("TORCHINDUCTOR_CACHE_DIR",),
    "cache/triton": ("TRITON_CACHE_DIR",),
    "cache/cuda": ("CUDA_CACHE_PATH",),
    "cache/miopen/db": ("MIOPEN_USER_DB_PATH",),
    "cache/miopen/kernels": ("MIOPEN_CUSTOM_CACHE_DIR",),
    "cache/mpl": ("MPLCONFIGDIR",),
    "cache/uv": ("UV_CACHE_DIR",),
    "cache/xdg": ("XDG_CACHE_HOME",),
    "cache/tmp": ("TMPDIR", "TEMP", "TMP", "JOBLIB_TEMP_FOLDER"),
}


def inference_env(base=None):
    env = dict(os.environ if base is None else base)
    # Librosa's optional joblib cache should stay disabled. Legacy Transformers
    # variables override HF_HUB_CACHE even when HF_HOME has been set.
    for key in ("PYTHONPATH", "PYTHONPYCACHEPREFIX", "LIBROSA_CACHE_DIR",
                "LIBROSA_CACHE_LEVEL", "LIBROSA_CACHE_VERBOSE", "LIBROSA_CACHE_COMPRESS",
                "LIBROSA_CACHE_MMAP", "HF_XET_CACHE", "HF_ASSETS_CACHE", "HUGGINGFACE_ASSETS_CACHE",
                "PYTORCH_PRETRAINED_BERT_CACHE", "PYTORCH_TRANSFORMERS_CACHE",
                "TRANSFORMERS_CACHE", "HUGGINGFACE_HUB_CACHE"):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    profile = models.home().absolute()
    for root in (profile, profile / "fallback"):
        try:
            for folder, keys in _FOLDERS.items():
                path = root / folder
                models.writable_folder(path)
                if "HF_HUB_CACHE" in keys:
                    try:
                        with (path / "version.txt").open(encoding="utf8") as marker:
                            marker.read(64)
                    except FileNotFoundError:
                        pass
                for key in keys:
                    env[key] = str(path)
            return env
        except (OSError, UnicodeError) as exc:
            if root != profile:
                raise OSError(tr("推理缓存目录不可写，请检查权限和磁盘空间。") + str(path)) from exc
