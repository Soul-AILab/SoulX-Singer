"""Windows ROCm installer eligibility. Only a successful HIP probe enables inference."""
import platform
import re
import sys

VERSION = "10.1.0"
FLAVOR = "rocm" + VERSION

# AMD's Windows matrix lists products, not entire RX series.
# https://rocm.docs.amd.com/en/docs-10.1.0/compatibility/compatibility-matrix.html
RADEON = {
    "gfx1100": ("RX 7900 XTX", "RX 7900 XT", "RX 7900 GRE", "PRO W7900 DUAL SLOT",
                "PRO W7900", "PRO W7800 48GB", "PRO W7800"),
    "gfx1101": ("RX 7800 XT", "RX 7700 XT", "RX 7700", "PRO W7700"),
    "gfx1102": ("RX 7600",),
    "gfx1200": ("RX 9060 XT LP", "RX 9060 XT", "RX 9060", "RX 9050", "RX 9050 (4GB)"),
    "gfx1201": ("RX 9070 XT", "RX 9070 GRE", "RX 9070", "AI PRO R9700S", "AI PRO R9700",
                "AI PRO R9600D", "AI PRO R9600"),
}
# Check the APU too. The same 840M display name spans two different architectures.
RYZEN = (
    ("gfx1151", "8065S", r"AI MAX\+ PRO 495"),
    ("gfx1151", "8060S", r"AI MAX\+ (?:(?:PRO )?395|392|388)"),
    ("gfx1151", "8050S", r"AI MAX (?:PRO 4(?:90|85)|(?:PRO )?3(?:90|85))"),
    ("gfx1151", "8040S", r"AI MAX PRO 380"),
    ("gfx1150", "890M", r"AI 9 HX (?:PRO )?[34]7[05]"),
    ("gfx1150", "880M", r"AI 9 (?:PRO 465|[34]65)"),
    ("gfx1152", "860M", r"AI 7 (?:PRO )?[34]50"),
    ("gfx1152", "840M", r"AI (?:7 345|5 (?:PRO 440|(?:PRO )?340))"),
    ("gfx1152", "820M", r"AI 5 330"),
    ("gfx1153", "840M", r"AI (?:7 445|5 (?:PRO 435|43[05]))"),
    ("gfx1103", "780M", r"(?:9 270|7 (?:PRO 250|2[56]0))"),
    ("gfx1103", "760M", r"5 (?:PRO 230|2[34]0)"),
    ("gfx1103", "740M", r"(?:5 (?:PRO 215|(?:PRO )?220)|3 (?:PRO )?210)"),
)
TARGETS = frozenset(RADEON).union(arch for arch, _, _ in RYZEN)


def compatible_os():
    version = getattr(sys, "getwindowsversion", lambda: None)()
    return (sys.platform == "win32" and sys.maxsize > 2**32
            and platform.machine().lower() in {"amd64", "x86_64"}
            and version is not None and version.build >= 22000)


def adapters():
    """Read Windows display names without a GPU runtime, WMI or a console."""
    import ctypes
    from ctypes import wintypes

    class Display(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("name", ctypes.c_wchar * 32),
                    ("description", ctypes.c_wchar * 128), ("flags", wintypes.DWORD),
                    ("device_id", ctypes.c_wchar * 128), ("key", ctypes.c_wchar * 128)]

    try:
        enum = ctypes.windll.user32.EnumDisplayDevicesW
        device = Display()
        device.cb = ctypes.sizeof(device)
        for index in range(64):
            if not enum(None, index, ctypes.byref(device), 0):
                break
            if "VEN_1002" in device.device_id.upper() or "RADEON" in device.description.upper():
                yield device.description
    except (AttributeError, OSError):
        return


def processor():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0]
    except (ImportError, OSError):
        return ""


def _normalize(text):
    return " ".join(text.upper().replace("(TM)", "").replace("™", "").split())


def devices(names, cpu):
    """Prefer a discrete GPU, but include other supported devices on hybrid systems."""
    result = {}
    labels = [(name, re.sub(r"^(?:AMD )?RADEON ", "", _normalize(name))) for name in names]
    for name, label in labels:
        for arch, products in RADEON.items():
            if label in products:
                result.setdefault(arch, name)
    cpu = _normalize(cpu)
    for arch, gpu, pattern in RYZEN:
        if re.search(r"\bRYZEN " + pattern + r"\b", cpu):
            for name, label in labels:
                if re.fullmatch(gpu + r"(?: GRAPHICS)?", label):
                    result.setdefault(arch, name)
    return result


def candidate(names, cpu):
    return next(iter(devices(names, cpu).values()), "")
