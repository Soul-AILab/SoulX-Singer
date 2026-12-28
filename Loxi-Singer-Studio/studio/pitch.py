"""Musical pitch-curve representation, smoothing, vibrato, monophonic note resolution, and batch lyrics."""

import math
import re
from dataclasses import replace

import numpy as np
from .i18n import tr

PITCH_STEP = 20  # 24 samples per quarter-note beat (PPQ=480)
HOP = 480
RATE = 24000


def midi_to_hz(midi):
    arr = np.asarray(midi, dtype=np.float64)
    out = np.where(arr > 0, 440.0 * np.power(2.0, (arr - 69.0) / 12.0), 0.0)
    return float(out) if np.ndim(midi) == 0 else out


def hz_to_midi(hz):
    arr = np.asarray(hz, dtype=np.float64)
    safe = np.maximum(arr, 1e-6)
    out = np.where(arr > 20.0, 69.0 + 12.0 * np.log2(safe / 440.0), 0.0)
    return float(out) if np.ndim(hz) == 0 else out


def normalize_curve(points):
    """Canonical sorted [[step_int, round_midi_float], ...] representation."""
    if not points:
        return []
    table = {}
    if isinstance(points, dict):
        items = points.items()
    else:
        items = points
    for step, midi in items:
        s = int(step)
        m = float(midi)
        if s >= 0 and math.isfinite(m) and 1.0 <= m <= 127.0:
            table[s] = round(m, 3)
    return [[s, table[s]] for s in sorted(table)]


def curve_dict(points):
    return {int(s): float(m) for s, m in (points or ())}


def smooth_values(values, radius=2):
    """Gaussian-weighted smoothing in semitone space preserving endpoints."""
    n = len(values)
    if n < 3 or radius < 1:
        return list(values)
    arr = np.asarray(values, dtype=np.float64)
    weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / max(0.8, radius * 0.6)) ** 2)
    out = np.empty_like(arr)
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        w = weights[lo - i + radius : hi - i + radius]
        out[i] = float(np.dot(arr[lo:hi], w) / np.sum(w))
    return out.tolist()


def apply_stroke(existing, stroke_points, smooth=True):
    """Interpolate a freehand [(tick, midi), ...] stroke onto PITCH_STEP grid and smooth."""
    if not stroke_points:
        return normalize_curve(existing)
    table = curve_dict(existing)
    cleaned = [
        (max(0.0, float(t)), max(1.0, min(127.0, float(m))))
        for t, m in stroke_points
    ]
    stroke_steps = {}
    if len(cleaned) == 1:
        t0, m0 = cleaned[0]
        stroke_steps[round(t0 / PITCH_STEP)] = m0
    else:
        for (t0, m0), (t1, m1) in zip(cleaned, cleaned[1:]):
            s0 = round(t0 / PITCH_STEP)
            s1 = round(t1 / PITCH_STEP)
            if s0 == s1:
                stroke_steps[s1] = m1
                continue
            direction = 1 if s1 > s0 else -1
            span = abs(s1 - s0)
            for k in range(span + 1):
                s = s0 + direction * k
                if s >= 0:
                    alpha = k / span
                    stroke_steps[s] = m0 + (m1 - m0) * alpha
    if smooth and len(stroke_steps) >= 4:
        keys = sorted(stroke_steps)
        # Smooth contiguous runs separately
        run_start = 0
        for idx in range(1, len(keys) + 1):
            if idx == len(keys) or keys[idx] - keys[idx - 1] > 1:
                run_keys = keys[run_start:idx]
                if len(run_keys) >= 4:
                    vals = smooth_values([stroke_steps[k] for k in run_keys], radius=2)
                    for k, v in zip(run_keys, vals):
                        stroke_steps[k] = v
                run_start = idx
    table.update(stroke_steps)
    return normalize_curve(table)


def erase_range(existing, tick_a, tick_b):
    lo = min(tick_a, tick_b)
    hi = max(tick_a, tick_b)
    s_lo = int(math.floor(lo / PITCH_STEP))
    s_hi = int(math.ceil(hi / PITCH_STEP))
    return [[s, m] for s, m in normalize_curve(existing) if not (s_lo <= s <= s_hi)]


def shift_curve_for_notes(existing, notes, indices, dt, dp):
    """Move hand-drawn points on [onset, end), without taking the next onset."""
    if not existing or (not dt and not dp):
        return existing
    table = curve_dict(existing)
    moved = {}
    ds = round(dt / PITCH_STEP)
    for i in indices:
        n = notes[i]
        for step in range(math.ceil(n.tick / PITCH_STEP), math.ceil(n.end / PITCH_STEP)):
            if step in table:
                value = table.pop(step)
                if step + ds >= 0:
                    moved[step + ds] = max(1.0, min(127.0, value + dp))
    table.update(moved)
    return normalize_curve(table)


def shift_measured(frames, bpm, notes, indices, dt, dp):
    """Translate measured 50 Hz samples at their original tempo, preserving gaps."""
    if not frames or not (dt or dp):
        return frames
    def frame(tick):
        return math.ceil(tick * 50 / (8 * bpm))

    spans = [(frame(notes[i].tick), frame(notes[i].end),
              frame(notes[i].tick + dt), frame(notes[i].end + dt)) for i in indices]
    result = list(frames)
    for start, end, _, _ in spans:
        count = max(0, min(len(frames), end) - start)
        result[start:start + count] = [0.] * count
    ratio = 2 ** (dp / 12)
    for start, end, dest, stop in spans:
        if dest < 0 or stop > 60001:
            continue  # project validation rejects moves outside the timeline
        if stop > len(result):
            result.extend([0.] * (stop - len(result)))
        count = min(stop - dest, end - start, max(0, len(frames) - start))
        result[dest:stop] = [v * ratio for v in frames[start:start + count]] + [0.] * (stop - dest - count)
    return result


def apply_vibrato(
    existing,
    notes,
    indices,
    bpm,
    depth_cents=65.0,
    rate_hz=5.6,
    onset_ratio=0.22,
    ai_f0=None,
):
    """Apply natural singing vibrato onto selected notes (or all notes if none selected)."""
    if not notes:
        return normalize_curve(existing)
    targets = [notes[i] for i in sorted(indices)] if indices else list(notes)
    table = curve_dict(existing)
    sec_per_tick = 60.0 / (bpm * 480.0)
    depth_semi = depth_cents / 100.0
    for n in targets:
        dur_sec = n.length * sec_per_tick
        if dur_sec < 0.18:
            continue
        s0 = int(math.ceil(n.tick / PITCH_STEP))
        s1 = int(math.floor(n.end / PITCH_STEP))
        onset_t = n.tick + n.length * onset_ratio
        fade_in = max(1.0, n.length * 0.18)
        fade_out = max(1.0, n.length * 0.12)
        steps = np.arange(s0, s1 + 1)
        base = measured_midi(steps * PITCH_STEP, bpm, ai_f0) if ai_f0 else np.full(len(steps), n.pitch)
        for s, natural_pitch in zip(steps, base):
            tick = s * PITCH_STEP
            center = table.get(s, natural_pitch)
            if tick <= onset_t or center <= 0:
                continue
            env_in = min(1.0, (tick - onset_t) / fade_in)
            env_out = min(1.0, max(0.0, (n.end - tick) / fade_out))
            env = 0.5 * (1.0 - math.cos(math.pi * env_in)) * 0.5 * (1.0 - math.cos(math.pi * env_out))
            t_sec = (tick - onset_t) * sec_per_tick
            osc = math.sin(2.0 * math.pi * rate_hz * t_sec) * depth_semi * env
            table[s] = max(1.0, min(127.0, center + osc))
    return normalize_curve(table)


def baseline_midi(notes, ticks, bpm):
    """Evaluate natural legato/portamento MIDI baseline at an array of ticks (0.0 in rests)."""
    t_arr = np.asarray(ticks, dtype=np.float64)
    out = np.zeros_like(t_arr, dtype=np.float64)
    if not notes:
        return out
    ordered = sorted(notes, key=lambda n: n.tick)
    glide_ticks = max(20.0, min(90.0, (0.055 * bpm * 480.0) / 60.0))
    for idx, n in enumerate(ordered):
        mask = (t_arr >= n.tick) & (t_arr < n.end)
        if np.any(mask):
            out[mask] = float(n.pitch)
        if idx > 0:
            prev = ordered[idx - 1]
            gap = n.tick - prev.end
            if gap == 0 and prev.pitch != n.pitch:
                center = 0.5 * (prev.end + n.tick)
                half = min(glide_ticks, prev.length * 0.45, n.length * 0.45)
                if half > 4.0:
                    lo = center - half
                    hi = center + half
                    g_mask = (t_arr >= lo) & (t_arr <= hi)
                    if np.any(g_mask):
                        u = (t_arr[g_mask] - lo) / (2.0 * half)
                        blend = 0.5 - 0.5 * np.cos(np.pi * u)
                        out[g_mask] = prev.pitch + (n.pitch - prev.pitch) * blend
    return out


def measured_midi(ticks, bpm, frames):
    """Sample a measured 50 Hz contour without bridging unvoiced frames."""
    ticks = np.asarray(ticks, dtype=np.float64)
    values = np.zeros_like(ticks)
    indices = np.rint(ticks * 50 / (8 * bpm)).astype(int)
    if frames is not None and len(frames):
        valid = (indices >= 0) & (indices < len(frames))
        values[valid] = np.asarray(frames)[indices[valid]]
    return hz_to_midi(values)


def composite_midi_curve(score, ticks, ai_f0=None):
    ticks = np.asarray(ticks, dtype=np.float64)
    # The note oscillator can audition an unrendered score. SVS requires measured F0.
    base = (baseline_midi(score.notes, ticks, score.bpm) if ai_f0 is None
            else measured_midi(ticks, score.bpm, ai_f0))
    if score.pitch_curve:
        table = curve_dict(score.pitch_curve)
        positions = ticks / PITCH_STEP
        for i, step in enumerate(np.rint(positions).astype(int)):
            # Phrase frames can be offset from both the clip clock and the
            # edit grid. Never turn a measured breath into a sung frame.
            if step not in table or (ai_f0 is not None and len(ai_f0) and not base[i]):
                continue
            offset = positions[i] - step
            neighbor = step + (1 if offset > 0 else -1)
            base[i] = table[step] + abs(offset) * (table.get(neighbor, table[step]) - table[step])
    return base


def phrase_f0_string(score, phrase, ai_f0=None):
    if score.control == "score" or not phrase:
        return None
    if ai_f0 is None or not len(ai_f0):
        raise ValueError(tr("请先合成 MIDI 以提取 AI 音高"))
    start_tick = phrase[0].tick
    end_tick = phrase[-1].end
    # Match exact duration sum used by DataProcessor
    cur = start_tick
    total_dur = 0.0
    for n in phrase:
        if n.tick > cur:
            total_dur += score.seconds(n.tick - cur)
        total_dur += score.seconds(n.length)
        cur = n.end
    n_frames = max(1, int(math.ceil(total_dur * RATE / HOP)) + 2)
    start_sec = score.seconds(start_tick)
    frame_secs = start_sec + np.arange(n_frames) * (HOP / RATE)
    frame_ticks = frame_secs * score.bpm * 480.0 / 60.0
    midi = composite_midi_curve(score, frame_ticks, ai_f0=ai_f0)
    # Clamp strictly outside phrase bounds
    outside = (frame_ticks < start_tick) | (frame_ticks >= end_tick)
    midi = np.where(outside, 0.0, midi)
    hz = midi_to_hz(midi)
    return " ".join(f"{float(v):.1f}" for v in hz)


def resolve_monophonic(notes, priority_indices=None):
    """Resolve note overlaps on a monophonic vocal lane by trimming/removing non-priority notes."""
    if not notes:
        return []
    priority = set(priority_indices or ())
    tagged = [(i in priority, i, n) for i, n in enumerate(notes) if n.length >= 1]
    # Resolve among priority notes first (keep earlier onset, trim previous tail)
    pri = sorted([n for is_p, _, n in tagged if is_p], key=lambda x: (x.tick, -x.length))
    fixed_pri = []
    for n in pri:
        n = replace(n, tick=max(0, int(n.tick)), length=max(1, int(n.length)), pitch=max(1, min(127, int(n.pitch))))
        if fixed_pri and n.tick < fixed_pri[-1].end:
            trimmed_len = n.tick - fixed_pri[-1].tick
            if trimmed_len >= 1:
                fixed_pri[-1] = replace(fixed_pri[-1], length=trimmed_len)
            else:
                n = replace(n, tick=fixed_pri[-1].end)
        fixed_pri.append(n)

    others = sorted([n for is_p, _, n in tagged if not is_p], key=lambda x: x.tick)
    # Carve each priority interval out of non-priority notes
    for p in fixed_pri:
        next_others = []
        for o in others:
            if o.end <= p.tick or o.tick >= p.end:
                next_others.append(o)
            else:
                if o.tick < p.tick:
                    left_len = p.tick - o.tick
                    if left_len >= 15:
                        next_others.append(replace(o, length=left_len))
                if o.end > p.end:
                    right_len = o.end - p.end
                    if right_len >= 15:
                        next_others.append(
                            replace(o, tick=p.end, length=right_len, slur=True if o.tick < p.tick else o.slur)
                        )
        others = next_others

    merged = sorted(fixed_pri + others, key=lambda x: x.tick)
    clean = []
    for n in merged:
        if clean and n.tick < clean[-1].end:
            trimmed = n.tick - clean[-1].tick
            if trimmed >= 1:
                clean[-1] = replace(clean[-1], length=trimmed)
            else:
                continue
        clean.append(n)
    return clean


def split_note_at(notes, index, tick):
    """Split notes[index] at tick into two contiguous notes, marking second with slur=True."""
    if not (0 <= index < len(notes)):
        return list(notes), set()
    n = notes[index]
    cut = int(tick)
    if cut <= n.tick + 10 or cut >= n.end - 10:
        cut = n.tick + n.length // 2
    if cut <= n.tick or cut >= n.end:
        return list(notes), {index}
    left = replace(n, length=cut - n.tick)
    right = replace(n, tick=cut, length=n.end - cut, slur=True)
    updated = sorted([*notes[:index], left, right, *notes[index + 1 :]], key=lambda x: x.tick)
    sel = {i for i, item in enumerate(updated) if item in (left, right)}
    return updated, sel


CONTINUATIONS = ("-", "—")


def resolve_slurs(notes, *, preserve_first=False):
    """Inherit the onset in time order, preserving indices used by the editor."""
    if not any(n.slur for n in notes):
        return notes
    result = list(notes)
    onset = None
    for i in sorted(range(len(notes)), key=lambda j: notes[j].tick):
        n = notes[i]
        if n.slur and onset is not None:
            if (n.lyric, n.phone) != (onset.lyric, onset.phone):
                result[i] = replace(n, lyric=onset.lyric, phone=onset.phone)
        else:
            # A cut, move or deletion may leave a continuation at a clip boundary.
            onset = result[i] = replace(n, slur=False) if n.slur and not preserve_first else n
    return result


def tokenize_lyrics(text):
    """Split mixed Chinese/English/hyphen lyric input into per-note tokens."""
    tokens = []
    # Consume the fallback one character at a time so Chinese text never
    # swallows the English word that follows it, even without whitespace.
    pattern = re.compile(r"""\[([^\]]+)\]|[A-Za-z]+(?:['’][A-Za-z]+)*|[^\s,.!?;:，。！？；：、"'“”‘’（）()]""")
    for m in pattern.finditer(text.strip().replace("—", "-")):
        tokens.append((m[1] or m[0]).strip())
    return [t for t in tokens if t]


def apply_lyrics_to_notes(notes, tokens, start_index=0, selected_indices=None):
    """Assign tokenized lyrics across selected notes or starting from start_index."""
    if not notes or not tokens:
        return list(notes)
    updated = list(notes)
    if selected_indices and len(selected_indices) > 1:
        targets = sorted(i for i in selected_indices if 0 <= i < len(updated))
    else:
        targets = list(range(max(0, start_index), len(updated)))
    for idx, tok in zip(targets, tokens):
        n = updated[idx]
        if tok in CONTINUATIONS:
            updated[idx] = replace(n, slur=True)
        else:
            updated[idx] = replace(
                n,
                lyric=tok,
                phone=n.phone if tok == n.lyric and not n.slur else "",
                slur=False,
            )
    return resolve_slurs(updated)


def draw_pitch(score, existing, stroke, frames):
    """Follow the pencil at the F0 grid resolution, skipping measured unvoiced gaps."""
    if not frames:
        return apply_stroke(existing, stroke, smooth=False)
    points = apply_stroke([], stroke, smooth=False)
    ticks = np.array([step for step, _ in points]) * PITCH_STEP
    base = measured_midi(ticks, score.bpm, frames)
    table = curve_dict(existing)
    table.update(point for point, pitch in zip(points, base) if pitch > 0)
    return normalize_curve(table)


def _pitch_grid(score, frames):
    """Fit the editable grid to the actual 50 Hz samples of each phrase."""
    from .score import render_phrases

    result = {}
    period = score.bpm * 8 * HOP / RATE
    for phrase in render_phrases(score):
        ticks = np.arange(phrase[0].tick, phrase[-1].end, period)
        values = measured_midi(ticks, score.bpm, frames)
        if not np.any(values):
            continue
        positions = ticks[values > 0] / PITCH_STEP
        values = values[values > 0]
        first = int(np.floor(positions[0]))
        positions -= first
        grid = np.arange(int(np.ceil(positions[-1])) + 1)
        initial = np.interp(grid, positions, values)
        pitch = initial.copy()
        # Compensate linear interpolation in composite_midi_curve. Spread
        # the residual between the same two cells, with bounded corrections.
        lo = np.floor(positions).astype(int)
        hi = np.ceil(positions).astype(int)
        frac = positions - lo

        def scatter(v):
            return (np.bincount(lo, v * (1 - frac), minlength=len(grid))
                    + np.bincount(hi, v * frac, minlength=len(grid)))

        weight = np.maximum(scatter(1.), 1.)
        for _ in range(4):
            residual = values - np.interp(positions, grid, pitch)
            pitch += scatter(residual) / weight
            np.clip(pitch, initial - .5, initial + .5, out=pitch)
        result.update(zip(grid + first, pitch))
    return result


def offset_pitch(score, indices, cents, frames):
    """Bake a relative adjustment into editable points. Keep rests and pitch detail."""
    if not frames or not cents:
        return score.pitch_curve
    table = curve_dict(score.pitch_curve)
    spans = []
    for i in sorted(indices):
        n = score.notes[i]
        if spans and spans[-1][1] == n.tick:
            spans[-1] = (spans[-1][0], n.end)
        else:
            spans.append((n.tick, n.end))
    contour = np.asarray(frames)
    fitted = _pitch_grid(score, contour)
    for start, end in spans:
        steps = np.arange(math.ceil(start / PITCH_STEP), math.ceil(end / PITCH_STEP))
        ticks = steps * PITCH_STEP
        base = measured_midi(ticks, score.bpm, contour)
        fade = min(.04 * score.bpm * 8, (end - start) / 2)
        for step, tick, pitch in zip(steps, ticks, base):
            if not pitch:
                continue
            edge = min(tick - start, end - tick)
            weight = .5 - .5 * math.cos(math.pi * min(1., edge / fade))
            if weight:
                current = table.get(step, fitted.get(step, pitch))
                table[step] = max(1., min(127., current + weight * cents / 100))
    return normalize_curve(table)
