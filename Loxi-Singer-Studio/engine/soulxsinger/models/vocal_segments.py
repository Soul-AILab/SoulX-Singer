"""Plan SVC windows in F0 frames, with a hard limit for the Whisper encoder."""
import numpy as np


def build_vocal_segments(
    f0, f0_rate=50, uv_frames_th=5, min_duration_sec=5.0, max_duration_sec=30.0,
    num_overlaps=1, ignore_silent_segments=True,
):
    """Return context windows and corresponding output intervals, in seconds."""
    if hasattr(f0, "detach"):
        f0 = f0.detach().float().cpu().numpy()
    curve = np.asarray(f0, dtype=np.float32).reshape(-1)
    minimum = max(1, round(min_duration_sec * f0_rate))
    maximum = max(1, round(max_duration_sec * f0_rate))
    cuts = [0]

    def cut(at):
        while at - cuts[-1] > maximum:
            # Leave at least a second for a voiced tail after a hard cut.
            # Even a one-frame remainder needs enough context for Whisper.
            reserve = min(maximum, max(1, round(f0_rate)))
            cuts.append(min(cuts[-1] + maximum, at - reserve))
        if at > cuts[-1]:
            cuts.append(at)

    # Preserve a little unvoiced context before the next onset.
    edges = np.flatnonzero(np.diff((curve == 0).astype(np.int8), prepend=0, append=0))
    for left, right in edges.reshape(-1, 2):
        if right - left >= uv_frames_th:
            cut(int(max(right - 5, (left + right) // 2)))
    cut(len(curve))

    windows, outputs = [], []
    start = 0
    while start + 1 < len(cuts):
        end = start + 1
        # The minimum is a preference. Merging a short lead-in with the next
        # window must never truncate the latter's encoder features.
        while (end + 1 < len(cuts) and cuts[end] - cuts[start] < minimum
               and cuts[end + 1] - cuts[start] <= maximum):
            end += 1
        context = max(0, start - num_overlaps)
        if cuts[end] - cuts[context] > maximum:
            context = start
        left, right = cuts[context], cuts[end]
        # Test the emitted interval, not the overlapping context. A short
        # syllable in a mostly silent interval is still audible.
        if not ignore_silent_segments or np.any(curve[cuts[start]:right] > 0):
            windows.append((left / f0_rate, right / f0_rate))
            outputs.append((cuts[start] / f0_rate, right / f0_rate))
        start = end
    return windows, outputs


def inference_windows(f0, f0_rate, duration):
    """Use detected phrases or bounded windows when the pitch detector found none."""
    if hasattr(f0, "detach"):
        f0 = f0.detach().float().cpu().numpy()
    # Resampling and F0 tracking may disagree by a fractional hop.
    frames = int(np.ceil(round(duration * f0_rate, 8)))
    curve = np.asarray(f0).reshape(-1)[:frames]
    if len(curve) < frames:
        curve = np.pad(curve, (0, frames - len(curve)), mode="edge" if len(curve) else "constant")
    windows, outputs = build_vocal_segments(
        curve, f0_rate=f0_rate, uv_frames_th=10, min_duration_sec=15, max_duration_sec=30
    )
    if not outputs:
        outputs = [(t, min(t + 30, duration)) for t in range(0, int(np.ceil(duration)), 30)]
        windows = [(max(0, min(left, right - 1)), right) for left, right in outputs]
    return ([(left, min(right, duration)) for left, right in windows],
            [(left, min(right, duration)) for left, right in outputs])
