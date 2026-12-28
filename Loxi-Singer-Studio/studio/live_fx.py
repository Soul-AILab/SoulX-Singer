"""A single isolated VST3 rack for interactive track monitoring."""

import base64
from collections import deque
from threading import Event, Thread
from copy import deepcopy
import json
import os
import sys
import time

import numpy as np
from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Qt, QTimer, Signal

from . import audio, fx
from .diagnostics import record
from .project import MASTER, mixdown
from .i18n import tr

BLOCK = 1024


class TrackInput:
    """Read only the requested samples, even for a take late in a long project."""

    def __init__(self, mix):
        self.mix = mix

    def __len__(self):
        return len(self.mix)

    def __getitem__(self, key):
        return self.mix[key]


def stems(project, tid, renders, vocal, include_audio, click, f0, *, interactive=False, preview=None):
    """Keep current inserts and fader out of the dry bus."""
    project = deepcopy(project)
    mastering = project.has_master_fx()
    project.master_effects = []
    if tid == MASTER:
        dry = mixdown(project, renders, vocal, include_audio, False, f0,
                      limit=False, interactive=True, preview=preview)
        backing = audio.PlaybackMix([], 0, {}, False)
        if click:
            backing.add_clicks(audio.metronome_track(len(dry), project.bpm, project.meter, audio.RATE))
        return dry, backing, 1.0
    track, _ = project.find(tid)
    others = [t for t in project.tracks if t.id != tid]
    if track.solo:
        others = [t for t in others if t.solo]
    gain = track.fader()
    track.pan = 0
    track.gain = 1
    track.mute = False
    track.effects = []
    project.tracks = [track]
    dry = mixdown(project, renders, vocal, True, False, f0, limit=False, interactive=interactive)
    if interactive:
        dry = TrackInput(dry)
    if not len(dry):
        raise ValueError(tr("当前轨没有可试听的片段，请检查片段静音状态"))
    project.tracks = others
    backing = mixdown(
        project,
        renders,
        vocal,
        include_audio,
        False,
        f0,
        limit=False,
        interactive=interactive,
        preview=preview,
    )
    if click:
        length = max(len(dry), len(backing))
        clicks = audio.metronome_track(length, project.bpm, project.meter, audio.RATE)
        if interactive and mastering:
            backing.monitor_clicks = clicks
        elif interactive:
            backing.add_clicks(clicks)
        else:
            clicks[: len(backing)] += backing
            backing = clicks
    return dry, backing, gain


class LiveRack(QObject):
    """Asynchronous, bounded audio exchange. The Qt thread never waits for DSP."""

    received = Signal(dict)
    failed = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.proc = None
        self.watch = QTimer(self, singleShot=True)
        self.watch.timeout.connect(lambda: self.fail(tr("插件无响应")))
        self.changes = {}
        self.coalesce = QTimer(self, singleShot=True, interval=12)
        self.coalesce.timeout.connect(self.flush_params)
        self.pending = False

    post_indices = ()

    def ensure(self, chain, post=()):
        if self.proc:
            return
        if not fx.available():
            raise ValueError(tr("请先启用 VST3"))
        inserts = fx.resolve(chain, live=True)
        # Append master inserts in the same process, after the editable rack.
        # Their indices never overlap the native editor's track indices.
        if post:
            inserts.extend(fx.resolve(post))
        self.post_indices = list(range(len(chain), len(inserts)))
        proc = self.proc = QProcess(self)
        if getattr(sys, "frozen", False):
            env = QProcessEnvironment.systemEnvironment()
            env.insert("LD_LIBRARY_PATH", os.getenv("LD_LIBRARY_PATH_ORIG", ""))
            proc.setProcessEnvironment(env)
        proc.setStandardErrorFile(QProcess.nullDevice())
        proc.readyReadStandardOutput.connect(self.read)
        self.host_pid = 0
        proc.started.connect(self._host_started)
        proc.finished.connect(self.exited)
        proc.errorOccurred.connect(self._process_error)
        exe, *args = fx.command()
        proc.start(exe, args + ["--live"])
        self.send(chain=inserts, rate=audio.RATE)
        self.watch.start(30000)

    def flush_params(self):
        self.coalesce.stop()
        if self.proc and self.changes:
            self.proc.write(b"".join(json.dumps({"param": value}).encode() + b"\n"
                                     for value in self.changes.values()))
        self.changes.clear()

    def send(self, **msg):
        if not self.proc:
            return
        if "param" in msg:
            param = msg["param"]
            self.changes[tuple(param[:2])] = param
            if not self.coalesce.isActive():
                self.coalesce.start()
            return
        if self.changes:
            self.flush_params()
        self.proc.write(json.dumps(msg).encode() + b"\n")

    def read(self):
        proc = self.sender()
        while proc is self.proc and proc.canReadLine():
            try:
                reply = json.loads(bytes(proc.readLine()))
                if "error" in reply:
                    return self.fail(reply["error"])
                if reply.get("more"):
                    self.pending = False
                if "audio" in reply:
                    self.pending = False
                    raw = base64.b64decode(reply["audio"], validate=True)
                    out = np.frombuffer(raw, "<f4").reshape(BLOCK, 2)
                    if not np.isfinite(out).all():
                        raise ValueError(tr("插件输出非有限值"))
                    reply["audio"] = out
                if not self.pending:
                    self.watch.stop()
                self.received.emit(reply)
            except Exception as exc:
                self.fail(str(exc))

    def request(self, block, active, seq, **bus):
        self.pending = True
        self.sent_at = time.monotonic()
        if not self.watch.isActive():
            self.watch.start(5000)
        self.send(
            audio=base64.b64encode(block.astype("<f4", copy=False).tobytes()).decode(),
            active=active,
            seq=seq,
            **bus,
        )

    def _host_started(self):
        if self.sender() is self.proc:
            self.host_pid = self.proc.processId()
            record("fx.started", task="live", code=self.host_pid)

    def _process_error(self, error):
        if self.sender() is not self.proc:
            return
        record("fx.process_error", task="live", code=self.host_pid, error=error.name)
        # A crashed process also emits finished, which carries the exit code.
        if error != QProcess.ProcessError.Crashed:
            self.fail(tr("插件进程通信或启动失败") + " · " + error.name)

    def exited(self, code, status):
        if self.sender() is self.proc:
            record("fx.exited", task="live", phase=f"pid-{self.host_pid}",
                   code=f"0x{code & 0xffffffff:08X}", error=status.name)
            self.fail(tr("插件宿主异常退出，请检查插件兼容性或修复宿主"))

    def fail(self, message):
        record("fx.abort", task="live", code=getattr(self, "host_pid", 0),
               phase="audio" if self.pending else "control")
        self.shutdown(abort=True)
        self.failed.emit(message)

    def shutdown(self, *, abort=False):
        self.coalesce.stop()
        self.changes.clear()
        proc, self.proc = self.proc, None
        self.pending = False
        self.watch.stop()
        if proc:
            if abort and proc.state() != QProcess.NotRunning:
                # A stalled plug-in must not block the transport during teardown.
                proc.finished.connect(proc.deleteLater)
                proc.kill()
                return
            proc.write(b'{"stop":true}\n')
            proc.closeWriteChannel()
            if proc.state() != QProcess.NotRunning and not proc.waitForFinished(500):
                proc.kill()
                proc.waitForFinished(500)
            proc.deleteLater()


def block_at(data, offset, loop=None, previous=None):
    # Never materialize a whole song to read two slices at a loop boundary.
    def read(pos, count):
        if isinstance(data, audio.PlaybackMix):
            return data.block(pos, count, previous)
        result = np.zeros((count, 2), dtype=np.float32)
        part = data[pos : pos + count]
        result[: len(part)] = part
        return result

    if not loop or offset + BLOCK <= loop[1]:
        return read(offset, BLOCK)
    start, end = loop
    first = end - offset
    remaining = BLOCK - first
    head = read(offset, first)
    tail = read(start, min(remaining, end - start))
    if len(tail) < remaining:
        tail = np.resize(tail, (remaining, 2))
    return np.concatenate((head, tail))


class OutputQueue:
    """Feed SDL independently of Qt repaints. Only the producer creates Sounds."""

    def __init__(self, channel):
        self.channel = channel
        self.blocks = deque()
        self.stop = Event()
        self.current = None
        self.error = None
        self.underruns = 0
        self.worker = Thread(target=self.run, daemon=True, name="Studio FX output")
        self.worker.start()

    def run(self):
        queued = None
        buffers = audio.SoundBuffers()
        try:
            while not self.stop.is_set():
                # The first wet block must replace any stale SDL queue on
                # resume. Use the stream state, not a possibly looping frame.
                if self.current is None or self.channel.get_queue() is None:
                    if queued is not None:
                        self.current = queued
                        queued = None
                    if self.blocks:
                        position, sound = self.blocks[0]
                        if self.current is None:
                            buffers.submit(self.channel.play, sound)
                            self.current = position
                        else:
                            if not self.channel.get_busy():
                                self.underruns += 1
                            buffers.submit(self.channel.queue, sound)
                            queued = position
                        self.blocks.popleft()
                self.stop.wait(.002)
        except Exception as exc:
            self.error = exc
        finally:
            self.channel.stop()
            buffers.clear()

    def close(self):
        self.stop.set()
        self.worker.join()
        if self.underruns:
            record("fx.queue_empty", task="live", code=self.underruns)


class Monitor(QObject):
    """Bounded prefetch with at most one DSP request in flight."""

    output = None

    moved = Signal(int)
    stopped = Signal()
    error = Signal(str)
    late_changed = Signal(bool)

    def __init__(self, parent, host, chain):
        super().__init__(parent)
        self.host = host
        self.chain = chain
        self.seq = 0
        self.channel = None
        self.buffers = audio.SoundBuffers()
        self.solo = self.bypass = self.automatic = False
        self.loop = None
        self.position = 0
        self.timer = QTimer(self, interval=4, timerType=Qt.PreciseTimer)
        self.timer.timeout.connect(self.pump)
        host.received.connect(self.receive)

    def prepare(self, stems):
        self.dry, self.backing, self.gain = stems
        self.master_input = isinstance(self.dry, audio.PlaybackMix)
        self.end = max(len(self.dry) + 2 * audio.RATE, len(self.backing))

    def start(self, position, player):
        self.pause()
        self.player = player
        self.watch = audio.OutputWatch()
        self.pygame = player.init()
        self.channel = self.pygame.mixer.Channel(0)
        self.channel.stop()
        self.start_output()
        self.last_gain = self.gain
        self.backing_gains = {}
        self.dry_gains = {}
        self.combined = bool(self.host.post_indices) and not self.master_input
        if self.combined:
            self.end = max(len(self.dry) + 2 * audio.RATE, len(self.backing)) + 2 * audio.RATE
        self.next = self.position = position
        self.ahead = 0
        self.routing = None
        # Restore recent delay/reverb history on a seek without replaying an
        # entire song. Only the edited chain needs this, never the master.
        self.fade_in = self.automatic and not self.combined and position > 0
        self.prime = None
        if position and isinstance(self.dry, TrackInput):
            count = min(position, 2 * audio.RATE)
            history = self.dry.mix.block(position - count, count)
            if np.any(history):
                self.prime = base64.b64encode(history.astype("<f4", copy=False)).decode()
        self.queued = self.ready = None
        self.offline = self.late = self.expired = False
        self.last_sample = None
        self.timer.start()
        self.pump()

    def start_output(self):
        # Non-SDL sinks can supply their own synchronous queue.
        if type(self.channel).__module__ == "pygame.mixer":
            self.output = OutputQueue(self.channel)

    def pause(self):
        self.seq += 1
        self.timer.stop()
        if self.output:
            self.output.close()
            self.output = None
        if self.channel is not None:
            self.channel.stop()
            self.buffers.clear()
            self.channel = None

    def host_lost(self):
        # Keep the current transport and backing mix. Retry the rack on next play.
        self.seq += 1
        self.offline = True
        self.ready = None

    def receive(self, msg):
        if msg.get("seq") == self.seq and self.channel is not None:
            if msg.get("more"):
                self.ahead += BLOCK
                self.pump()
                return
            self.ready = msg["audio"]
            # Submit the mastered block on arrival, especially after a seek.
            # Don't wait for another GUI timer tick to queue the next request.
            if self.output or self.master_input or self.combined or self.automatic:
                self.pump()

    def pump(self):
        try:
            self.feed()
        except Exception as exc:
            self.pause()
            self.error.emit(str(exc))

    def missed_deadline(self):
        # Wait for the first wet block on startup. After that, allow one
        # playing block plus half the queued block before switching to dry.
        if self.ready is not None or not self.host.pending or self.last_sample is None:
            return False
        if self.expired:
            return True
        elapsed = time.monotonic() - self.host.sent_at
        if self.master_input or self.combined:
            # Never bypass a limiter because the GUI or the host was delayed.
            # The host watchdog will report a persistent stall.
            return False
        if self.output and self.output.blocks:
            return False
        if self.automatic:
            # A repaint can delay both Qt events while SDL drains its queue.
            # An empty queue alone must not punch through a master limiter.
            if self.channel.get_busy() or elapsed < 3 * BLOCK / audio.RATE:
                return False
        elif self.channel.get_busy() and elapsed < 1.5 * BLOCK / audio.RATE:
            return False
        # Discard the late reply even if playback has wrapped back to this beat.
        self.seq += 1
        self.ahead = 0
        self.expired = True
        return True

    def feed(self):
        ch = self.channel
        if ch is None:
            return
        if self.output:
            if self.output.error:
                raise self.output.error
            current = self.output.current
            if current is not None and current != self.position:
                self.position = current
                self.moved.emit(current)
                if self.channel is not ch:
                    return
            # Native editors can stall the event loop while serializing hundreds
            # of controls. Keep a short reserve beyond SDL's single queued block.
            full = len(self.output.blocks) >= 3 or (
                self.next >= self.end and (self.output.blocks or ch.get_busy()))
        else:
            full = ch.get_queue() is not None or (
                self.next >= self.end and self.queued is None and ch.get_busy())
        if full:
            if self.watch.stalled(("pending", self.position)):
                # Invalidate outstanding plug-in replies before resetting SDL.
                self.pause()
                self.pygame = self.player.reopen_output()
                self.channel = self.pygame.mixer.Channel(0)
                self.start_output()
                self.ahead = 0
                self.next = self.position
                self.queued = self.ready = self.last_sample = None
                self.expired = False
                self.timer.start()
            return
        self.watch.clear()
        if self.queued is not None:
            self.position = self.queued
            self.queued = None
            self.moved.emit(self.position)
        dry = self.offline or self.missed_deadline()
        if dry and self.automatic and not self.offline:
            # A slow automatic insert must not leak unprocessed vocals.
            self.host.fail(tr("插件处理超时，改用缓存播放"))
            return
        if self.next < self.end and (dry or self.ready is not None):
            source = block_at(self.dry, self.next, self.loop) if dry else self.ready
            if self.combined and not dry:
                mixed = source.copy()
            else:
                mixed = (np.zeros_like(source) if self.solo else
                         block_at(self.backing, self.next, self.loop, self.backing_gains))
                audio.add_faded(mixed, source, self.gain, self.last_gain)
            if dry != self.late:
                self.late = dry
                if self.last_sample is not None:
                    # Smooth the discontinuity on both edges of a bypass.
                    mixed[:64] += (self.last_sample - mixed[0]) * np.linspace(
                        1, 0, 64, dtype=np.float32
                    )[:, None]
                if not self.offline:
                    self.late_changed.emit(dry)
            self.last_sample = mixed[-1].copy()
            clicks = getattr(self.backing, "monitor_clicks", None)
            if clicks is not None:
                mixed += block_at(clicks, self.next, self.loop)
            self.last_gain = self.gain
            count = BLOCK if self.loop else min(BLOCK, self.end - self.next)
            self.player.observe(mixed[:count])
            sound = audio.Player._sound(self.pygame, np.clip(mixed[:count], -1, 1), self.fade_in)
            self.fade_in = False
            if self.output:
                self.output.blocks.append((self.next, sound))
            else:
                self.buffers.submit(ch.queue, sound)
                self.queued = self.next
            self.next += count
            self.ready = None
        if self.loop and self.next >= self.loop[1]:
            start, end = self.loop
            self.next = start + (self.next - start) % (end - start)
        if self.next >= self.end:
            if not ch.get_busy() and self.queued is None and not (self.output and self.output.blocks):
                self.pause()
                self.stopped.emit()
            return
        if not self.offline and not self.host.pending:
            active = (
                []
                if self.bypass
                else [i for i, row in enumerate(self.chain) if row["enabled"]]
            )
            self.expired = False
            routing = (tuple(active), self.solo, self.loop)
            if self.routing is not None and routing != self.routing:
                self.seq += 1
                self.ahead = 0
            self.routing = routing
            offset = self.next + self.ahead
            if self.loop and offset >= self.loop[1]:
                lo, hi = self.loop
                offset = lo + (offset - lo) % (hi - lo)
            block = block_at(self.dry, offset, self.loop, self.dry_gains)
            options = {}
            if self.prime:
                options["prime"], self.prime = self.prime, None
            if self.combined:
                backing = (np.zeros_like(block) if self.solo else
                           block_at(self.backing, offset, self.loop, self.backing_gains))
                # The editable track must be processed before its pan / gain.
                # Send the exact same ramp as in normal playback.
                if self.gain is self.last_gain:
                    options["gain"] = np.asarray(self.gain).tolist()
                else:
                    gains = np.zeros_like(block)
                    audio.add_faded(gains, np.ones_like(block), self.gain, self.last_gain)
                    options["gains"] = base64.b64encode(gains.astype("<f4", copy=False)).decode()
                self.host.request(block, active, self.seq, post=self.host.post_indices,
                                  mix=base64.b64encode(backing.astype("<f4", copy=False)).decode(),
                                  **options)
            else:
                if self.master_input and self.host.post_indices:
                    active = self.host.post_indices
                self.host.request(block, active, self.seq, **options)
