import gc
from pathlib import Path

import numpy as np
import soundfile as sf


def release():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def fast_yin_f0_50hz(audio_24k, hop=480, sr=24000, fmin=55.0, fmax=1100.0, threshold=0.18):
    """Vectorized FFT-YIN 50 Hz F0 estimator for clean dry vocals when RMVPE is unavailable."""
    y = np.asarray(audio_24k, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=-1)
    n_frames = int(np.ceil(len(y) / hop))
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    win = 1024
    w = win // 2
    tau_min = max(2, int(sr / fmax))
    tau_max = min(w - 2, int(np.ceil(sr / fmin)))
    padded = np.pad(y, (w // 2, max(win, n_frames * hop - len(y) + w)))
    starts = np.arange(n_frames) * hop
    windows = np.lib.stride_tricks.sliding_window_view(padded, win)
    f0 = np.empty(n_frames, dtype=np.float32)
    for offset in range(0, n_frames, 256):
        frames = windows[starts[offset : offset + 256]]
        f0[offset : offset + len(frames)] = _yin_frames(frames, sr, fmin, fmax, threshold, tau_min, tau_max)
    return f0


def _yin_frames(frames, sr, fmin, fmax, threshold, tau_min, tau_max):
    w = frames.shape[1] // 2
    rms = np.sqrt(np.mean(frames[:, :w] * frames[:, :w], axis=1))
    f0 = np.zeros(len(frames), dtype=np.float32)
    voiced = np.where(rms > 0.008)[0]
    if not len(voiced):
        return f0
    active = frames[voiced]
    fft_len = 2048
    f_full = np.fft.rfft(active, n=fft_len, axis=1)
    f_half = np.fft.rfft(active[:, :w], n=fft_len, axis=1)
    corr = np.fft.irfft(f_full * np.conj(f_half), n=fft_len, axis=1)[:, : tau_max + 2]
    sq = active * active
    csum = np.pad(np.cumsum(sq, axis=1), ((0, 0), (1, 0)))
    e0 = csum[:, w : w + 1]
    taus = np.arange(tau_max + 2)
    etau = csum[:, taus + w] - csum[:, taus]
    diff = np.maximum(0.0, e0 + etau - 2.0 * corr)
    cmnd = np.ones_like(diff)
    running = np.cumsum(diff[:, 1:], axis=1)
    cmnd[:, 1:] = diff[:, 1:] * np.arange(1, tau_max + 2)[None, :] / np.maximum(running, 1e-9)
    search = cmnd[:, tau_min : tau_max + 1]
    below = search < threshold
    has_dip = np.any(below, axis=1)
    first_below = np.argmax(below, axis=1) + tau_min
    global_min = np.argmin(search, axis=1) + tau_min
    tau = np.where(has_dip, first_below, global_min)
    for k, frame_idx in enumerate(voiced):
        t = int(tau[k])
        while has_dip[k] and t + 1 <= tau_max and cmnd[k, t + 1] < cmnd[k, t]:
            t += 1
        if cmnd[k, t] >= 0.35:
            continue
        if 1 <= t < tau_max + 1:
            y0, y1, y2 = cmnd[k, t - 1], cmnd[k, t], cmnd[k, t + 1]
            denom = 2.0 * (2.0 * y1 - y2 - y0)
            shift = (y2 - y0) / denom if abs(denom) > 1e-9 else 0.0
            best_tau = t + np.clip(shift, -0.5, 0.5)
        else:
            best_tau = float(t)
        hz = sr / max(best_tau, 1e-4)
        if fmin <= hz <= fmax:
            f0[frame_idx] = hz
    return f0


def extract_f0_50hz(source_or_samples, sr=24000, extractor=None):
    """Extract 50 Hz (hop=480 @ 24kHz) F0 contour using RMVPE when present or FFT-YIN fallback."""
    if extractor is not None:
        import librosa

        if isinstance(source_or_samples, (str, Path)):
            audio_16k, _ = librosa.load(str(source_or_samples), sr=16000)
        else:
            y = np.asarray(source_or_samples, dtype=np.float32)
            if y.ndim > 1:
                y = y.mean(axis=-1)
            audio_16k = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
        frames = []
        for pos in range(0, len(audio_16k), 160000):
            left = max(0, pos - 16000)
            end = min(len(audio_16k), pos + 160000)
            chunk = audio_16k[left : min(len(audio_16k), end + 16000)]
            contour = extractor.model.infer_from_audio(chunk)
            index = (pos - left) // 160
            frames.extend(contour[index : index + (end - pos + 159) // 160 : 2])
        return np.asarray(frames, dtype=np.float32)
    if isinstance(source_or_samples, (str, Path)):
        y, orig_sr = sf.read(str(source_or_samples), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if orig_sr != 24000:
            import librosa

            y = librosa.resample(y, orig_sr=orig_sr, target_sr=24000)
        return fast_yin_f0_50hz(y, hop=480, sr=24000)
    y = np.asarray(source_or_samples, dtype=np.float32)
    if sr != 24000:
        import librosa

        y = librosa.resample(y, orig_sr=sr, target_sr=24000)
    return fast_yin_f0_50hz(y, hop=480, sr=24000)


def load_pitch(job):
    from preprocess.tools.f0_extraction import F0Extractor

    return F0Extractor(job["models"]["pitch"][0], job["device"])


def pitch_analysis(job, sources, out, extractor=None):
    import librosa

    if extractor is None:
        extractor = load_pitch(job)
    paths = []
    # Keep the RMVPE activation window bounded; trim contextual overlap at joins.
    for i, src in enumerate(sources):
        audio, _ = librosa.load(src, sr=16000)
        frames = []
        for pos in range(0, len(audio), 160000):
            left = max(0, pos - 16000)
            end = min(len(audio), pos + 160000)
            chunk = audio[left : min(len(audio), end + 16000)]
            contour = extractor.model.infer_from_audio(chunk)
            index = (pos - left) // 160
            frames.extend(contour[index : index + (end - pos + 159) // 160 : 2])
        p = out / f"pitch-{i}.npy"
        np.save(p, np.asarray(frames, dtype=np.float32))
        paths.append(str(p))
    del extractor
    release()
    return paths


def load_asr(job):
    from funasr import AutoModel

    return AutoModel(
        model=str(Path(job["models"]["asr"][0]).parent),
        device=job["device"],
        disable_update=True,
    )


def load_rosvot(job):
    from preprocess.tools.note_transcription.model import NoteTranscriber
    return NoteTranscriber(job["models"]["rosvot"], job["device"])


def load_english(job):
    from parakeet import Parakeet
    return Parakeet(job["models"]["parakeet"][0], job["device"])


def transcribe(j, out, extractor=None, asr=None, recognizer=None):
    import librosa
    from transcription import aligned_notes, chinese_words, windows, word_grid

    f0 = np.load(pitch_analysis(j, [j["source"]], out, extractor)[0])
    if not np.any(f0 > 40):
        raise ValueError("没有检测到稳定的人声音高，请先分离人声或选择清晰的干声")
    audio, _ = librosa.load(j["source"], sr=24000)
    english = j.get("language", "zh") == "en"
    spans = list(windows(f0, len(audio)))
    grids = []
    if asr is None:
        asr = load_english(j) if english else load_asr(j)
    for a, b in spans:
        curve = f0[a//480:(b+479)//480]
        words = []
        if np.any(curve > 40):
            chunk = librosa.resample(audio[a:b], orig_sr=24000, target_sr=16000)
            if english:
                words = asr.words(chunk)
            else:
                results = asr.generate(chunk, output_timestamp=True)
                words = chinese_words(results[0]) if results else []
        grids.append(word_grid(words, (b-a)/24000, curve))
    if asr is not None and not j.get("resident_models"):
        del asr
        release()
    if recognizer is None:
        recognizer = load_rosvot(j)
    events, slurs = [], []
    for (a,b), (boundaries,labels) in zip(spans,grids):
        curve = f0[a//480:(b+479)//480]
        if not np.any(curve > 40):
            continue
        predicted = recognizer.predict(audio[a:b], boundaries)
        notes, ties = aligned_notes(predicted, boundaries, labels, curve, "la" if english else "啦")
        events.extend([[round(x+a/24000,6),round(y+a/24000,6),p,t] for x,y,p,t in notes])
        slurs.extend(ties)
    if not events:
        raise ValueError("ROSVOT 未检测到有效音符，请选择清晰的干声")
    return dict(notes=events, slurs=slurs, f0=[round(float(v), 1) for v in f0],
                backend="rosvot", language="en" if english else "zh",
                recognized_words=sum(bool(t) for _,labels in grids for t in labels))


def load_separator(j):
    import torch
    import yaml
    from ml_collections import ConfigDict
    from preprocess.tools.vocal_separation.modules.bs_roformer.mel_band_roformer import (
        MelBandRoformer,
    )

    weight, config = j["models"]["separate"]
    with open(config, encoding="utf8") as f:
        cfg = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))
    model = MelBandRoformer(**cfg.model)
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
    dev = torch.device(j["device"])
    if dev.type == "cuda":
        model.half()
    model.to(dev).eval()
    cfg.inference.chunk_size = 44100 * 3
    cfg.inference.batch_size = 1
    return cfg, model


def separate(j, out, separator=None):
    import librosa
    import torch
    from preprocess.tools.vocal_separation.utils.model_utils import demix

    cfg, model = separator if separator is not None else load_separator(j)
    dev = torch.device(j["device"])
    audio, _ = librosa.load(j["source"], sr=44100, mono=False)
    if audio.ndim == 1:
        audio = np.stack([audio, audio])
    result = demix(cfg, model, audio[:2], dev, "mel_band_roformer")
    vocal = result["Vocals"]
    sf.write(out / "vocals.wav", vocal.T, 44100)
    sf.write(out / "accompaniment.wav", (audio[:2] - vocal).T, 44100)
    return dict(audio=str(out / "vocals.wav"), backing=str(out / "accompaniment.wav"))
