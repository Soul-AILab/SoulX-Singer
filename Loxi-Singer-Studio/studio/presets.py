from pathlib import Path
import json
from .models import home
from .i18n import tr

DIRECTORY = Path(__file__).resolve().parents[1] / "engine" / "examples" / "presets"
DEFAULT = DIRECTORY / "ZH_SPK_0_0.flac"


def voices(take=0):
    for code, lang in (("ZH", tr("普通话")), ("EN", tr("英语"))):
        for singer in range(25):
            yield (
                f"{lang} {singer + 1:02}",
                DIRECTORY / f"{code}_SPK_{singer}_{take}.flac",
            )


LABELS = {
    p.name: f"{label} · {letter}"
    for take, letter in enumerate("AB")
    for label, p in voices(take)
}


def is_personal(path):
    return Path(path).parent.parent == home() / "voices"


def preferences():
    """Per-user aliases and visibility, never part of the portable preset IDs."""
    try:
        data = json.loads((home() / "voices" / "presets.json").read_text(encoding="utf8"))
        return {k: v for k, v in data.items() if k in LABELS and isinstance(v, dict)}
    except (OSError, ValueError, AttributeError):
        return {}


def label(path):
    p = Path(path or DEFAULT)
    if p.parent == DIRECTORY:
        default = LABELS.get(p.name, p.name)
        pref = preferences().get(p.name)
        if pref:
            name, _, take = default.partition(" · ")
            return f"{pref.get('singer', name)} · {pref.get('name', take)}"
        return default
    if p.parent.suffix == ".media" and p.stem[64:66] == "--":
        return p.stem[66:]
    if is_personal(p):
        try:
            singer = json.loads((p.parent / "singer.json").read_text(encoding="utf8"))
            for take in singer["takes"] + singer.get("retired", []):
                if take["file"] == p.name:
                    return f"{singer['name']} · {take['name']}"
        except (OSError, ValueError, TypeError, KeyError):
            pass
    return p.name


def portable(path):
    p = Path(path).resolve()
    if p.parent == DIRECTORY and p.with_suffix(".flac").name in LABELS:
        return "preset://" + p.name
    return None


def resolve(value):
    name = value.removeprefix("preset://")
    p = Path(name)
    if (
        name != p.name
        or p.suffix not in (".wav", ".flac", ".json")
        or p.with_suffix(".flac").name not in LABELS
    ):
        raise ValueError(tr("无法识别预设音色 ") + name)
    return str(DIRECTORY / (p.with_suffix(".flac") if p.suffix == ".wav" else p))
