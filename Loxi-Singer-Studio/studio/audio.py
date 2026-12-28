from collections import OrderedDict, deque
from threading import Event, Lock, Thread
import os
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import soundfile as sf

from .pitch import composite_midi_curve, midi_to_hz
from .i18n import tr
from .diagnostics import record

RATE = 44100


def peak_bins(samples, block):
    """Full-scale peaks, including every channel and any final partial bin."""
    samples = np.asarray(samples)
    if not len(samples):
        return np.empty(0, dtype=np.float32)
    values = np.abs(samples)
    if values.ndim == 2:
        # Reduce complete bins in a single pass over interleaved channels.
        block *= values.shape[1]
        values = values.reshape(-1)
    return np.maximum.reduceat(values, np.arange(0, len(values), block))


def tone(pitch, length):
    t = np.arange(length, dtype=np.float32) / RATE
    phase = t * (2 * np.pi * 440 * 2 ** ((pitch - 69) / 12))
    env = (
        np.minimum(1, t / 0.009)
        * np.minimum(1, np.maximum(0, length / RATE - t) / 0.034)
        * np.exp(-1.3 * t)
    )
    return (
        0.24
        * env
        * (np.sin(phase) + 0.28 * np.sin(2 * phase) + 0.12 * np.sin(3 * phase))
    )


_decode_cache = OrderedDict()
_cache_lock = Lock()
_MAX_CACHE_BYTES = 128 * 1024 * 1024


def resample(y, source, target):
    """Windowed-sinc polyphase conversion, bounded workspace for long stems."""
    if source == target or not len(y):
        return y
    import math
    gcd = math.gcd(source, target)
    up, down = target // gcd, source // gcd
    cutoff = min(1.0, target / source)
    radius = min(128, math.ceil(18 / cutoff))
    offsets = np.arange(1-radius, radius+1)
    phases = np.arange(up)[:, None] / up
    delta = offsets - phases
    weights = np.sinc(delta * cutoff) * np.sinc(delta / radius)
    weights = (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)
    out = np.empty((round(len(y)*target/source), y.shape[1]), dtype=np.float32)
    # A single view per channel avoids materialising a samples × taps × channels
    # matrix. The fractional phase repeats every "up" output frames.
    block = max(up, (65536 // up) * up)
    center, phase = np.divmod(np.arange(block) * down, up)
    kernel = weights[phase]
    for ch in range(y.shape[1]):
        padded = np.pad(y[:, ch], (radius - 1, radius), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius)
        for start in range(0, len(out), block):
            dst = out[start:start + block, ch]
            indices = center[:len(dst)] + (start * down // up)
            np.einsum("ij,ij->i", kernel[:len(dst)], windows[indices], out=dst)
    return out


def _decode(path_str, rate=RATE):
    y, sr = sf.read(path_str, always_2d=True, dtype="float32")
    y = resample(y[:, :2], sr, rate)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    y = np.ascontiguousarray(y, dtype=np.float32)
    y.setflags(write=False)
    return y


def read_audio(path, rate=RATE):
    p = Path(path).resolve()
    st = p.stat()
    key = (p, st.st_mtime_ns, st.st_size, st.st_ctime_ns, st.st_ino, rate)
    with _cache_lock:
        if key in _decode_cache:
            _decode_cache.move_to_end(key)
            return _decode_cache[key]
    samples = _decode(p, rate)
    if samples.nbytes <= _MAX_CACHE_BYTES:
        with _cache_lock:
            _decode_cache[key] = samples
            _decode_cache.move_to_end(key)
            used = sum(item.nbytes for item in _decode_cache.values())
            while used > _MAX_CACHE_BYTES or len(_decode_cache) > 64:
                _, evicted = _decode_cache.popitem(last=False)
                used -= evicted.nbytes
    return samples


def curve_tone(s, ai_f0=None):
    """Synthesize MIDI preview with continuous phase-integrated F0 when pitch_curve is drawn."""
    total = round(s.seconds(s.end) * RATE)
    if total <= 0 or not s.notes:
        return np.zeros(max(0, total), dtype=np.float32)
    hop = round(RATE * 0.005)  # 5 ms control grid for silky continuous pitch modulation
    grid = np.arange(0, total + hop, hop, dtype=np.float64)
    grid_ticks = (grid / RATE) * s.bpm * 480.0 / 60.0
    midi_grid = composite_midi_curve(s, grid_ticks, ai_f0)
    hz_grid = midi_to_hz(midi_grid)
    sample_idx = np.arange(total, dtype=np.float64)
    hz = np.interp(sample_idx, grid, hz_grid)
    mono = np.zeros(total, dtype=np.float32)
    # Render contiguous voiced phrases with smooth attack/release envelope
    for n in s.notes:
        a, b = (round(s.seconds(t) * RATE) for t in (n.tick, n.end))
        a = max(0, min(total, a))
        b = max(a, min(total, b))
        if b <= a:
            continue
        seg_hz = hz[a:b]
        phase = np.cumsum(2.0 * np.pi * seg_hz / RATE)
        t = np.arange(b - a, dtype=np.float32) / RATE
        dur = (b - a) / RATE
        env = (
            np.minimum(1.0, t / 0.009)
            * np.minimum(1.0, np.maximum(0.0, dur - t) / 0.034)
            * np.exp(-1.1 * t)
        )
        wave = (
            0.24
            * env
            * (np.sin(phase) + 0.28 * np.sin(2.0 * phase) + 0.12 * np.sin(3.0 * phase))
        )
        mono[a:b] += np.where(seg_hz > 20, wave, 0).astype(np.float32)
    return mono


def metronome_track(length_samples, bpm, meter, rate=RATE):
    """Generate stereo woodblock-style metronome click track aligned to project beats."""
    out = np.zeros((length_samples, 2), dtype=np.float32)
    beat_sec = 60.0 / max(20.0, float(bpm))
    click_len = int(0.028 * rate)
    t = np.arange(click_len, dtype=np.float32) / rate
    env = np.exp(-t * 150.0) * np.minimum(1.0, t / 0.0015)
    hi = (0.22 * env * (np.sin(2 * np.pi * 1180 * t) + 0.35 * np.sin(2 * np.pi * 2360 * t))).astype(np.float32)
    lo = (0.14 * env * (np.sin(2 * np.pi * 780 * t) + 0.25 * np.sin(2 * np.pi * 1560 * t))).astype(np.float32)
    beat = 0
    while True:
        pos = round(beat * beat_sec * rate)
        if pos >= length_samples:
            break
        clip = hi if (beat % max(1, int(meter))) == 0 else lo
        n = min(click_len, length_samples - pos)
        out[pos : pos + n, 0] += clip[:n]
        out[pos : pos + n, 1] += clip[:n]
        beat += 1
    return out


def soundtrack(s, render="", use_backing=True, ai_f0=None):
    if render:
        signal = read_audio(render).copy()
    else:
        if s.control != "score" and (s.pitch_curve or ai_f0 or s.source_f0):
            mono = curve_tone(s, ai_f0 or s.original_f0() or None)
        else:
            mono = np.zeros(round(s.seconds(s.end) * RATE), dtype=np.float32)
            for n in s.notes:
                a, b = (round(s.seconds(t) * RATE) for t in (n.tick, n.end))
                mono[a:b] += tone(n.pitch, b - a)
        signal = np.repeat(mono[:, None], 2, axis=1)
    if s.backing and use_backing:
        acc = read_audio(s.backing)
        if len(acc) > len(signal):
            signal = np.pad(signal, ((0, len(acc) - len(signal)), (0, 0)))
        else:
            signal = signal.copy()
        signal[: len(acc)] += 0.65 * acc
    return np.clip(signal, -1, 1)


# Five milliseconds of de-clicking on a fader move, shared by the two monitors.
_FADE = np.linspace(1, 0, round(RATE * 0.005), dtype=np.float32)[:, None]


def add_faded(signal, samples, gain, previous, offset=0):
    signal += samples * gain
    if previous is not gain and offset < len(_FADE):
        ramp = _FADE[offset : offset + len(samples)]
        signal[:len(ramp)] += samples[:len(ramp)] * (previous - gain) * ramp


class PlaybackMix:
    """Time-aligned post-insert clips. Only the control thread replaces fader values."""

    def __init__(self, parts, length, gains, limit):
        self.parts = parts
        self.length = length
        self.gains = gains
        self.limit = limit
        self.monitor_clicks = None

    def __len__(self):
        return self.length

    def __array__(self, dtype=None, copy=None):
        result = self.block(0, self.length)
        return result.astype(dtype, copy=False) if dtype is not None else result

    def __getitem__(self, key):
        if isinstance(key, slice) and key.step is None:
            start, end, _ = key.indices(self.length)
            return self.block(start, max(0, end - start))
        return np.asarray(self)[key]

    def add_clicks(self, clicks):
        self.length = max(self.length, len(clicks))
        self.parts.append((0, clicks, None))
        self.gains[None] = 1.0

    def block(self, offset, count, previous=None):
        # One snapshot for all overlapping clips, with a short ramp to avoid clicks.
        gains = self.gains.copy()
        signal = np.zeros((count, 2), dtype=np.float32)
        for start, samples, tid in self.parts:
            lo = max(0, start - offset)
            hi = min(count, start + len(samples) - offset)
            if hi <= lo:
                continue
            gain = gains[tid]
            chunk = samples[offset + lo - start : offset + hi - start]
            old = previous.get(tid, gain) if previous else gain
            add_faded(signal[lo:hi], chunk, gain, old, lo)
        if previous is not None:
            previous.update(gains)
        return np.clip(signal, -1, 1, out=signal) if self.limit else signal


class OutputWatch:
    """SDL can report busy forever even though it no longer drains the queue."""

    def __init__(self):
        self.reopened = None
        self.clear()

    def clear(self):
        self.mark = None
        self.since = 0

    def stalled(self, mark):
        now = time.monotonic()
        if mark != self.mark:
            self.mark = mark
            self.since = now
            return False
        if now - self.since < 1.0:
            return False
        if self.reopened is not None and now - self.reopened < 10:
            raise RuntimeError(tr("请检查「设置 → 音频设备」后重试。"))
        self.reopened = now
        self.clear()
        return True


class SoundBuffers:
    """Keep SDL's playing, queued and retiring sounds alive outside its callback.

    Releasing the last Python reference inside SDL_mixer can re-enter the
    channel callback on macOS. Only retire sounds on the submitting thread.
    """

    def __init__(self):
        self.recent = deque(maxlen=3)

    def clear(self):
        self.recent.clear()

    def submit(self, send, sound):
        self.recent.append(sound)
        send(sound)


class Player:
    output = ""
    # SDL queues one block beyond the one playing. Give the Windows producer
    # ~46 ms to run between UI repaints and coarse scheduler wakeups.
    stream_frames = 2048 if os.name == "nt" else 1024

    def switch_output(self, name):
        import pygame
        self.stop()
        old = Player.output
        self.channel = None
        pygame.mixer.quit()
        Player.output = name
        self.switching = True
        try:
            self.init()
        except Exception:
            pygame.mixer.quit()
            self.switching = False
            Player.output = old
            self.init()
            raise
        finally:
            self.switching = False

    def __init__(self):
        self.channel = None
        self.preview = None
        self.playback_buffers = SoundBuffers()
        self.preview_buffers = SoundBuffers()
        self.note_buffers = SoundBuffers()
        self.peaks = deque(maxlen=16)
        self.producer = self.error = None
        self.loop_region = None
        self.watch = OutputWatch()
        self.mix = None

    def init(self):
        import pygame

        if not pygame.mixer.get_init():
            options = dict(frequency=RATE, size=-16, channels=2, buffer=512, allowedchanges=0)
            try:
                pygame.mixer.init(**options, devicename=self.output or None)
            except pygame.error:
                if not self.output or getattr(self, "switching", False):
                    raise
                # A saved output may have been unplugged between sessions.
                pygame.mixer.quit()
                pygame.mixer.init(**options)
                Player.output = ""
        return pygame

    def play(self, signal, start, loop_region=None):
        self.stop()
        pygame = self.init()
        self.loop_region = loop_region if isinstance(signal, PlaybackMix) else None
        sample = round(start * RATE)
        if self.loop_region and sample >= self.loop_region[1]:
            sample = self.loop_region[0]
        if sample >= len(signal):
            return False
        if isinstance(signal, PlaybackMix):
            self.watch = OutputWatch()
            self.start_stream(pygame, signal, sample)
        else:
            self.channel = pygame.mixer.Channel(0)
            self.playback_buffers.submit(
                self.channel.play, self._sound(pygame, signal[sample:], sample > 0)
            )
        return True

    def start_stream(self, pygame, signal, sample):
        # Keep at most one block queued. Only the GUI thread
        # starts streams, and stops the old producer before replacing SDL.
        self.channel = pygame.mixer.Channel(0)
        self.mix = signal
        self.cancel = Event()
        self.submitted = (sample, sample)
        self.producer = Thread(
            target=self._stream, args=(pygame, signal, sample), daemon=True
        )
        self.producer.start()

    def reopen_output(self):
        # Reopen the same device without changing the user's preference.
        import pygame
        self.stop()
        pygame.mixer.quit()
        self.switching = True
        try:
            return self.init()
        finally:
            self.switching = False

    @staticmethod
    def _sound(pygame, samples, fade):
        pcm = np.ascontiguousarray(samples * 32767, dtype=np.int16)
        if fade:
            edge = min(round(0.005 * RATE), len(pcm))
            pcm[:edge] = pcm[:edge] * np.linspace(0, 1, edge)[:, None]
        return pygame.sndarray.make_sound(pcm)

    def source_frame(self, pos):
        # Keep submitted positions monotonic across wraps for the stall detector.
        if self.loop_region:
            left, right = self.loop_region
            if pos >= right:
                return left + (pos - right) % (right - left)
        return pos

    def stream_block(self, signal, pos, previous):
        frame = self.source_frame(pos)
        if not self.loop_region:
            return signal.block(frame, min(self.stream_frames, len(signal) - frame), previous)
        left, right = self.loop_region
        first = signal.block(frame, min(self.stream_frames, right - frame), previous)
        if len(first) == self.stream_frames:
            return first
        # Never drain SDL or restart the producer at a cycle boundary. Even a
        # loop shorter than one buffer needs at most two reads from the mix.
        n = self.stream_frames - len(first)
        tail = signal.block(left, min(right - left, n), previous)
        if len(tail) < n:
            tail = np.resize(tail, (n, 2))
        return np.concatenate((first, tail))

    def observe(self, samples):
        # Single producer, bounded queue. Never call Qt from the audio thread.
        if len(samples):
            self.peaks.append(np.abs(samples).max(axis=0))

    def _stream(self, pygame, signal, start):
        previous = {}
        try:
            pos = start
            while self.loop_region or pos < len(signal):
                # SDL can keep a stale queue after stop(). Replace it on the
                # first submit only. pos stays monotonic even across loop wraps.
                first = pos == start
                while not first and self.channel.get_queue() is not None:
                    if self.cancel.wait(0.004):
                        return
                if self.cancel.is_set():
                    return
                samples = self.stream_block(signal, pos, previous)
                self.observe(samples)
                self.playback_buffers.submit(
                    self.channel.play if first else self.channel.queue,
                    self._sound(pygame, samples, first and pos > 0),
                )
                # Publish one immutable snapshot for the transport thread.
                self.submitted = (pos, pos + len(samples))
                pos += len(samples)
        except Exception as exc:
            record("playback.error", error=type(exc).__name__)
            self.error = str(exc)

    def playback_time(self, elapsed):
        """Constrain the UI clock to the block SDL is actually playing."""
        if self.producer is None:
            return elapsed
        # Read thread completion first so the final snapshot cannot be stale.
        finished = not self.producer.is_alive()
        start, end = self.submitted
        # Before the first submit the queue can still refer to the old stream.
        if start == end:
            return self.source_frame(start) / RATE
        queued = self.channel.get_queue() is not None
        if queued:
            # The last submitted block is still waiting behind its predecessor.
            start, end = max(0, start - self.stream_frames), start
        elif finished and not self.channel.get_busy():
            return end / RATE
        if self.watch.stalled((start, end, queued)):
            record("playback.stall")
            # Replay at most the current block. Wall time includes the stall
            # and must never be used to skip forward in the song.
            mix = self.mix
            self.start_stream(self.reopen_output(), mix, start)
            return self.source_frame(start) / RATE
        # Never stop before the last sound drains, even with a slow audio clock.
        return self.source_frame(max(start, min(elapsed * RATE, end - 1))) / RATE

    def audition(self, pitch, velocity=100):
        pygame = self.init()
        y = (tone(pitch, int(0.28 * RATE)) * (velocity / 100) * 32767).astype(np.int16)
        self.note_buffers.submit(
            pygame.mixer.Channel(1).play,
            pygame.sndarray.make_sound(np.repeat(y[:, None], 2, axis=1))
        )

    def play_reference(self, path, start=0, end=None):
        """Seek in source frames. Queue bounded chunks even for long imports."""
        self.stop_reference()
        pygame = self.init()
        self.stream = sf.SoundFile(path)
        try:
            sr = self.stream.samplerate
            self.stream.seek(round(start * sr))
            self.remaining = min(len(self.stream), round(end * sr) if end is not None else len(self.stream)) - self.stream.tell()
            if self.remaining <= 0:
                raise ValueError(tr("试听范围为空"))
            self.preview = pygame.mixer.Channel(2)
            self.preview_buffers.submit(self.preview.play, self.reference_chunk(True))
        except Exception:
            self.stop_reference()
            raise

    def reference_chunk(self, first=False):
        import pygame
        sr = self.stream.samplerate
        block = self.stream.read(min(self.remaining, 2 * sr), always_2d=True, dtype="float32")
        self.remaining -= len(block)
        y = resample(block[:, :2], sr, RATE)
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        edge = min(len(y), round(0.004 * RATE))
        if first:
            y[:edge] *= np.linspace(0, 1, edge)[:, None]
        if not self.remaining and edge:
            y[-edge:] *= np.linspace(1, 0, edge)[:, None]
        pcm = np.ascontiguousarray(np.clip(y, -1, 1) * 32767, dtype=np.int16)
        return pygame.sndarray.make_sound(pcm)

    def reference_playing(self):
        if self.preview is None:
            return False
        if self.remaining and self.preview.get_queue() is None:
            self.preview_buffers.submit(self.preview.queue, self.reference_chunk())
        return self.preview.get_busy()

    def stop_reference(self):
        if self.preview is not None:
            self.preview.stop()
            self.preview_buffers.clear()
            self.preview = None
        if getattr(self, "stream", None) is not None:
            self.stream.close()
            self.stream = None

    def stop(self):
        if self.producer:
            self.cancel.set()
            self.producer.join()
            self.producer = None
        self.peaks.clear()
        self.error = None
        self.mix = None
        if self.channel:
            channel, self.channel = self.channel, None
            channel.stop()
            self.playback_buffers.clear()
