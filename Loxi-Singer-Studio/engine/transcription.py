"""Time alignment shared by local and server-side transcription. Time base is the source."""

import re

import numpy as np


def windows(f0, samples):
    # ROSVOT has 4000 frames at hop 128 and 24 kHz. Use a conservative
    # 18 s cap. Prefer the middle of a breath to cutting a sustained vowel.
    start = 0
    while samples - start > 18 * 24000:
        offset = start // 480
        search = f0[offset + 350 : offset + 900]
        silence = np.flatnonzero(np.diff(np.r_[False, search < 40, False])).reshape(
            -1, 2
        )
        if len(silence):
            a, b = max(silence, key=lambda span: span[1] - span[0])
            cut = 350 + int((a + b) // 2)
        else:
            cut = 800
        end = start + cut * 480
        yield start, end
        start = end
    if start < samples:
        yield start, samples


def chinese_words(result):
    tokens = result.get("text", "").replace("@", "").split()
    stamps = result.get("timestamp", [])
    if len(tokens) != len(stamps):
        # Keep spaces between English words when splitting unspaced Han text.
        tokens = re.findall(r"[a-zA-Z]+(?:['’][a-zA-Z]+)*|[\u3400-\u9fff]|\d", " ".join(tokens))
    return [(a / 1000, b / 1000, w) for w, (a, b) in zip(tokens, stamps)]


def word_grid(words, seconds, f0):
    """Build boundaries between syllables and rests. Extend vowels into voiced gaps."""
    spans = []
    for a, b, text in words:
        a = max(0.0, a, spans[-1][1] if spans else 0.0)
        b = min(seconds, b)
        if text and b - a >= 0.02:
            spans.append([a, b, text])
    if not spans:
        return [], []
    times, labels = [], []
    if spans[0][0] >= 0.02:
        times.append(spans[0][0])
        labels.append(None)
    for i, (_, end, word) in enumerate(spans):
        labels.append(word)
        following = spans[i + 1][0] if i + 1 < len(spans) else seconds
        gap = f0[round(end * 50) : round(following * 50)]
        if len(gap) >= 5:
            # Require 100 ms unvoiced before treating a gap as a breath.
            runs = np.flatnonzero(
                np.convolve((gap < 40).astype(int), np.ones(5), "valid") == 5
            )
            if len(runs):
                end += runs[0] / 50
                times.append(end)
                labels.append(None)
        if i + 1 < len(spans):
            times.append(following)
    return times, labels


def aligned_notes(predicted, boundaries, labels, f0, placeholder):
    """ROSVOT forces word boundaries to be note boundaries too. Preserve one-to-many slurs."""
    notes, slurs = [], []
    last_word = None
    for a, b, pitch, idx in predicted:
        if not 0 < pitch < 128 or b - a < 0.015:
            last_word = None
            continue
        text = labels[idx] if labels else None
        if not text:
            # Unrecognised words may still have a sung melody. Reject hallucinated
            # notes in silence and trim unvoiced leading/trailing margins.
            first = round(a * 50)
            voiced = np.flatnonzero(f0[first : round(b * 50)] > 40)
            if len(voiced) < 2:
                last_word = None
                continue
            a = max(a, (first + int(voiced[0]) - 1) / 50)
            b = min(b, (first + int(voiced[-1]) + 2) / 50)
        if boundaries:
            if idx and abs(a - boundaries[idx - 1]) < 0.003:
                a = boundaries[idx - 1]
            if idx < len(boundaries) and abs(b - boundaries[idx]) < 0.003:
                b = boundaries[idx]
        # ASR can timestamp the vowel after a short voiced attack. Absorb
        # only an adjacent, unlabelled pickup that reaches this note's pitch.
        # Keep the original F0 glide and never consume an actual lyric.
        if (
            text and last_word is not None and idx == last_word + 1
            and not labels[last_word] and not slurs[-1]
            and notes[-1][1] - notes[-1][0] <= 0.14 + 1e-6
            and abs(a - notes[-1][1]) < 0.003
        ):
            frame = round(a * 50) - 1
            if 0 <= frame < len(f0) and f0[frame] > 40:
                end_pitch = 69 + 12 * np.log2(f0[frame] / 440)
                if abs(end_pitch - pitch) <= 1:
                    a = notes.pop()[0]
                    slurs.pop()
        slur = bool(text) and idx == last_word and a - notes[-1][1] < 0.02
        if slur and notes[-1][2] == pitch:
            notes[-1][1] = b
        else:
            notes.append([a, b, pitch, text or placeholder])
            slurs.append(slur)
        last_word = idx
    return notes, slurs
