def check_part(part):
    start, end = part["time"]
    durations = [float(x) for x in part["duration"].split()]
    count = len(durations)
    if not (
        isinstance(start, int)
        and isinstance(end, int)
        and 0 <= start < end <= 600000
        and 0 < count <= 1500
        and all(0 < x <= 65 for x in durations)
        and sum(durations) <= 65
        and abs(sum(durations) - (end - start) / 1000) < 0.15
    ):
        raise ValueError("invalid timing")
    for key in ("phoneme", "note_pitch", "note_type"):
        if len(part[key].split()) != count or len(part[key]) > count * 100:
            raise ValueError("unaligned notes")
    if any(not 0 <= int(v) <= 127 for v in part["note_pitch"].split()):
        raise ValueError("invalid MIDI pitch")
    if any(v not in ("1", "2", "3") for v in part["note_type"].split()):
        raise ValueError("invalid note type")
    f0 = part.get("f0", "").split()
    if len(f0) > 3300 or any(not 0 <= float(x) < 5000 for x in f0):
        raise ValueError("invalid F0")
