"""Runtime installation plans. The desktop distributions already include uv."""
import os
import re
import shutil
import sys
from pathlib import Path

from . import amd_wheels, windows_amd
from .models import ENGINE, managed_python
from .torch_download import VERSIONS

PYPI = "https://pypi.org/simple"
MIRROR = "https://mirrors.aliyun.com/pypi/simple"
PYTHON_MIRROR = "https://registry.npmmirror.com/-/binary/python-build-standalone"


def uv_path():
    name = "uv.exe" if os.name == "nt" else "uv"
    candidates = [ENGINE.parent / "tools" / name, Path(sys.executable).parent / name]
    return next((str(p) for p in candidates if p.exists()), shutil.which("uv") or name)


def cuda_flavor(driver):
    """Conservative 12.8 GA driver targets and 11.x minor compatibility floors."""
    match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?$", str(driver).strip())
    if not match:
        return "cpu"
    version = tuple(map(int, match.groups("0")))
    windows = sys.platform == "win32"
    if version >= ((570, 65, 0) if windows else (570, 26, 0)):
        return "cu128"
    if version >= ((452, 39, 0) if windows else (450, 80, 2)):
        return "cu118"
    return "cpu"


def local_python():
    if not getattr(sys, "frozen", False) and sys.version_info[:2] == (3, 10):
        exe = Path(sys.executable)
        if exe.name.lower() == "pythonw.exe":
            exe = exe.with_name("python.exe")
        if exe.is_file():
            return str(exe)
    return "3.10"


def install_commands(cuda=False, *, external=False, targets=()):
    uv = uv_path()
    flavor = "cu128" if cuda is True else cuda or "cpu"
    windows_hip = flavor == windows_amd.FLAVOR and not external
    if windows_hip and not windows_amd.compatible_os():
        raise ValueError("AMD ROCm 10.1.0 requires Windows 11 x64.")
    env = str(managed_python(flavor))
    if flavor == "rocm6.4" and sys.platform != "linux":
        raise ValueError("The ROCm runtime requires Linux.")
    packages = [uv, "pip", "install", "--python", env]
    deps = packages + ["-r", str(ENGINE / "requirements.txt")]
    if flavor == windows_amd.FLAVOR:
        # The installer substitutes the verified AMD SDK and PyTorch files.
        pins = amd_wheels.requirements(targets)
        torch = packages + pins
        deps.extend(pins)
    else:
        # Exact local versions also switch an existing Linux CPU environment to CUDA.
        version = "2.8.0" if flavor == "rocm6.4" else VERSIONS[flavor]
        build = version if sys.platform == "darwin" else f"{version}+{flavor}"
        torch = packages + [f"torch=={build}", f"torchaudio=={build}"]
        if sys.platform != "darwin":
            torch += ["--index-url", "https://download.pytorch.org/whl/" + flavor]
    verify = "import torch, torchaudio, transformers, soundfile, funasr, psutil; print(torch.__version__)"
    if external:
        # Recheck previously installed CUDA runtimes too, e.g. after a driver change.
        verify += """
if torch.version.cuda and not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable. Check the NVIDIA driver or install the CPU runtime.")
"""
    elif flavor.startswith("cu"):
        # Importing torch alone also succeeds with an incompatible driver.
        expected = {"cu118": "11.8", "cu128": "12.8"}[flavor]
        verify += f"""
if torch.version.cuda != {expected!r} or not torch.cuda.is_available():
    raise RuntimeError("CUDA {expected} unavailable. Update the NVIDIA driver or select another runtime.")
x = torch.ones((8, 8), device="cuda", dtype=torch.float16)
if (x @ x)[0, 0].item() != 8:
    raise RuntimeError("CUDA FP16 test failed")
print(torch.cuda.get_device_name(), torch.version.cuda)
"""
    if windows_hip:
        verify += f"""
import sys, torchvision, diffusers, librosa
sys.path.insert(0, {str(ENGINE)!r})
from cli import inference, inference_svc
from importlib.metadata import version
if (torch.__version__ != {amd_wheels.TORCH!r}
        or getattr(torch.version, "rocm", None) != {windows_amd.VERSION!r}
        or version("torchvision") != {amd_wheels.VISION!r}
        or version("torchaudio") != {amd_wheels.AUDIO!r}):
    raise RuntimeError("Expected AMD's Windows PyTorch {amd_wheels.TORCH}")
"""
    if windows_hip or flavor == "rocm6.4" or external:
        verify += """
if getattr(torch.version, "hip", None):
    import json, sys
    if not torch.cuda.is_available():
        if sys.platform == "win32":
            raise RuntimeError("ROCm unavailable. Check the Radeon driver and supported GPUs.")
        raise RuntimeError("ROCm unavailable. Check GPU compatibility and /dev/kfd permissions.")
    x = torch.ones((8, 8), device="cuda", dtype=torch.float16)
    if (x @ x)[0, 0].item() != 8:
        raise RuntimeError("ROCm FP16 test failed")
    if sys.platform == "win32":
        # The vocoder and separator also need FFT kernels on this adapter.
        if not torch.isfinite(torch.fft.rfft(x.float(), n=1024)).all().item():
            raise RuntimeError("ROCm FFT test failed")
    free, total = torch.cuda.mem_get_info()
    print("LOXI_HIP " + json.dumps([torch.cuda.get_device_name(), torch.version.hip, free, total]))
"""
        if not external:
            verify += 'else: raise RuntimeError("Expected PyTorch with ROCm support")'
    interpreter = ["--managed-python", "--python", "3.12"] if windows_hip else ["--python", local_python()]
    return [
        [uv, "venv", "--allow-existing", *interpreter, str(Path(env).parent.parent)],
        torch,
        deps,
        [env, "-c", verify],
    ]


def installer_env():
    env = dict(os.environ, UV_NATIVE_TLS="true", PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    if sys.platform == "win32":
        # A writable runtime may still disallow hardlinks from uv's cache.
        env["UV_LINK_MODE"] = "copy"
    env.setdefault("UV_HTTP_TIMEOUT", "900")
    env.pop("PYTHONPATH", None)
    if getattr(sys, "frozen", False):
        env["LD_LIBRARY_PATH"] = env.get("LD_LIBRARY_PATH_ORIG", "")
    return env


def channels(cmd, mirrors):
    """Retry one failed stage at the official source, never mix PyPI indexes."""
    if cmd[1] == "venv" and cmd[cmd.index("--python") + 1] in ("3.10", "3.12"):
        if mirrors and "UV_PYTHON_INSTALL_MIRROR" not in os.environ:
            yield cmd, {"UV_PYTHON_INSTALL_MIRROR": PYTHON_MIRROR}
    elif cmd[1:3] == ["pip", "install"]:
        if "--index-url" in cmd:
            # Linux torch needs the PyTorch repository including CUDA libraries.
            if mirrors and not cmd[-1].endswith("/rocm6.4"):
                base = ("https://mirror.sjtu.edu.cn/pytorch-wheels" if cmd[-1].endswith("/cu118")
                        else "https://mirror.nju.edu.cn/pytorch/whl")
                yield cmd[:-1] + [base + "/" + cmd[-1].split("/")[-1]], {}
        else:
            if mirrors:
                yield cmd + ["--index-url", MIRROR], {}
            yield cmd + ["--index-url", PYPI], {}
            return
    yield cmd, {}
