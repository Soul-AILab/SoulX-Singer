"""Bounded, project-local pre-fader audio for the interactive transport."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
from threading import Event, Lock

import numpy as np

from . import fx


# Each job launches a separate native plug-in host. Keep the bound even during
# rapid stop/restart, when cancelled hosts may still be shutting down.
_workers = ThreadPoolExecutor(max_workers=min(3, os.cpu_count() or 1),
                              thread_name_prefix="preview-fx")
_long_track = Lock()


class InsertCache:
    def __init__(self, budget=384 * 1024**2):
        self.budget = budget
        self.lock = Lock()
        self.entries = OrderedDict()
        self.used = 0

    def process(self, track, clips, first, rate, build_bus, cancel):
        chain = fx.resolve(track.effects)
        request = dict(chain=chain, rate=rate)
        # Include actual audio, ordering and relative placement. Don't allocate
        # or hash minutes of silence between clips on a hit.
        digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode())
        for start, samples in clips:
            digest.update(f"{start-first}:{samples.shape}:{samples.dtype}:".encode())
            digest.update(np.ascontiguousarray(samples))
        for path in sorted({row["path"] for row in chain}):
            digest.update(fx.fingerprint(Path(path)).encode())
        key = digest.digest()
        if cancel.is_set():
            raise fx.Cancelled()
        with self.lock:
            hit = self.entries.get(track.id)
            if hit and hit[0] == key:
                self.entries.move_to_end(track.id)
                return hit[1]
        def run():
            if cancel.is_set():
                raise fx.Cancelled()
            return fx.invoke(request, build_bus(), cancel=cancel)

        # Long stereo buses also need copies in the plug-in process. Avoid
        # allocating several large input/output pairs at the same time.
        span = max(start + len(samples) for start, samples in clips) - first
        if (span + 2 * rate) * 8 > 64 * 1024**2:
            with _long_track:
                wet = run()
        else:
            wet = run()
        wet.setflags(write=False)
        with self.lock:
            if cancel.is_set():
                raise fx.Cancelled()
            previous = self.entries.pop(track.id, None)
            if previous:
                self.used -= previous[1].nbytes
            if wet.nbytes <= self.budget:
                while self.used + wet.nbytes > self.budget:
                    _, (_, old) = self.entries.popitem(last=False)
                    self.used -= old.nbytes
                self.entries[track.id] = key, wet
                self.used += wet.nbytes
        return wet


class Preview:
    """A single cancellable mix preparation. Never used for export."""

    def __init__(self, cache, progress):
        self.cache = cache
        self.progress = progress
        self.cancel = Event()

    def render(self, render_track, tracks):
        if not tracks:
            return []
        self.progress(0, len(tracks))
        futures = [_workers.submit(render_track, track) for track in tracks]
        try:
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                self.progress(done, len(tracks))
            # Preserve summation order regardless of which host finished first.
            return [f.result() for f in futures]
        except Exception:
            self.cancel.set()
            for future in futures:
                future.cancel()
            raise
