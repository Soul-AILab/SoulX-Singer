"""Bridge between the project, the modeless FX inspector and the main transport."""

from copy import deepcopy
from dataclasses import replace
import time

from . import fx
from .effects import Effects
from .project import MASTER
from .i18n import tr


class FXMixer:
    fx_panel = None
    mix_cancel = None
    warming = False
    warm_timer = None
    edit_fx_tid = None
    cached_chain = None
    fx_gesture = None
    fx_geometry = None

    def effects(self):
        self.open_fx(self.target[0])

    def open_fx(self, tid, index=None):
        if self.take:
            return self.status(tr("请先结束录制"))
        resume = self.playing or self.preparing
        panel = self.fx_panel
        if panel and panel.tid != tid:
            if panel.busy:
                panel.show()
                panel.raise_()
                return
            if not panel.flush_editor():
                return
            self.stop()
            panel.done(0)
            panel = None
        if not panel:
            if resume or self.warming:
                self.stop()
            panel = self.fx_panel = Effects(self, tid)
            if self.fx_geometry:
                panel.restoreGeometry(self.fx_geometry)
            else:
                # Leave the transport and track headers accessible on first open.
                bounds = self.frameGeometry().intersected(
                    self.screen().availableGeometry()
                )
                panel.resize(
                    min(870, max(700, bounds.width() - 405)),
                    min(560, max(390, bounds.height() - 235)),
                )
                panel.move(
                    max(bounds.left(), bounds.right() - panel.width() - 18),
                    max(bounds.top(), bounds.bottom() - panel.height() - 48),
                )
            if resume:
                self.play()
        panel.transport = panel.monitor.automatic = False
        panel.idle_timer.stop()
        if index is not None:
            if panel.editor == index:
                panel.restore_native()
                return
            if not panel.flush_editor():
                return
            panel.list.setCurrentRow(index)
            panel.native()
        else:
            panel.show()
            panel.raise_()
            panel.activateWindow()
            panel.search.setFocus()
            panel.search.selectAll()

    def toggle_fx_strip(self, tid):
        self.fx_expanded.symmetric_difference_update({tid})
        self.draw_tracks()
        self.track_area.widget().layout().activate()
        self.track_area.ensureWidgetVisible(
            next(r["head"] for r in self._track_rows if r["id"] == tid), 0, 2
        )

    def edit_insert(self, tid, operation, index, value=None):
        if self.take:
            self.status(tr("请先结束录制"))
            self.draw_tracks()
            return
        panel = self.fx_panel
        active = panel and panel.tid == tid
        if active and operation != "toggle" and not panel.flush_editor():
            return
        chain = deepcopy(self.project.find(tid)[0].effects)
        if operation == "insert":
            plugin = fx.registry().get(value)
            if not plugin or len(chain) >= 16:
                return self.status(tr("无法添加，每轨最多 16 个效果器"))
            chain.insert(
                index, dict(id=value, name=plugin["name"], params={}, enabled=True)
            )
        elif not (0 <= index < len(chain)):
            return
        elif operation == "toggle":
            chain[index]["enabled"] = value
        elif operation == "remove":
            chain.pop(index)
        elif operation == "move" and index != value:
            chain.insert(value, chain.pop(index))
            index = value
        else:
            return
        if active:
            panel.chain[:] = chain
            if operation == "toggle":
                panel.draw(index)
                panel.publish()
            else:
                panel.rebuild(index)
        else:
            self.set_track(tid, "effects", chain)

    def publish_fx(self, tid, chain, gesture):
        """Commit without interrupting DSP. Coalesce slider motion into one undo step."""
        track = self.project.fx_target(tid)
        if track.effects == chain:
            return
        if tid == MASTER:
            project = replace(self.project, master_effects=deepcopy(chain))
        else:
            new = replace(track, effects=deepcopy(chain))
            project = replace(
                self.project,
                tracks=[new if t.id == tid else t for t in self.project.tracks],
            )
        if not gesture:
            project.validate()
        now = time.monotonic()
        if not (
            gesture
            and self.fx_gesture
            and self.fx_gesture[0] == gesture
            and self.fx_gesture[1] is self.project
            and now - self.fx_gesture[2] < 0.65
        ):
            self.history = (self.history + [(self.project, self.target)])[-100:]
        self.fx_gesture = (gesture, project, now) if gesture else None
        self.future.clear()
        self.project = project
        self.signal_cache = None
        self.auto_save.start()
        self.title.setText(
            project.title + ("  •" if gesture or project.data() != self.saved else "")
        )
        if not gesture:
            self.draw_tracks()

    def flush_fx(self):
        return self.fx_panel is None or self.fx_panel.flush_editor()

    def discard_fx(self):
        if self.fx_panel:
            self.stop()
            # Qt can ignore close() on an already hidden master inspector.
            self.fx_panel.done(0)

    def stop(self):
        if self.warm_timer is not None:
            self.warm_timer.stop()
        self.warming = False
        if self.mix_cancel is not None:
            self.mix_cancel.set()
            self.mix_cancel = None
        if self.fx_panel:
            self.fx_panel.monitor.pause()
            self.fx_panel.retire_if_hidden()
        super().stop()

    def invalidate_audio(self, *args):
        if self.fx_panel:
            self.fx_panel.buffers = None
        super().invalidate_audio(*args)

    def transport_rack(self):
        """Select one live chain at a transport boundary. Never displace a user's editor."""
        panel = self.fx_panel
        if panel and not panel.transport:
            return
        tid = None
        if self.edit_fx_tid:
            for track, clip in self.project.audible():
                if (track.id == self.edit_fx_tid and (clip.notes or clip.path)
                        and self.cached_chain != (track.id, track.effects)
                        and any(row["enabled"] for row in track.effects)):
                    tid = track.id
                    break
        if not tid and self.project.has_master_fx():
            tid = MASTER
        if panel and panel.tid != tid:
            # This hidden rack owns neither an editor nor a running transport.
            # Detach before done() so it cannot cancel a pending vocal request.
            self.fx_panel = None
            panel.done(0)
            panel = None
        if tid and not panel and fx.available():
            self.fx_panel = Effects(self, tid)
            self.fx_panel.transport = True

    def preload_edit_rack(self, track):
        """Overlap plug-in startup with synthesis. No audio is sent until Play."""
        if (self.playing or self.preparing or self.warming or self.exporting or self.take
                or not any(row["enabled"] for row in track.effects)):
            return
        self.edit_fx_tid = track.id
        self.transport_rack()
        panel = self.fx_panel
        if panel and panel.transport and panel.tid == track.id:
            try:
                panel.ensure_rack()
            except Exception:
                # Loading is speculative. The normal transport will report errors.
                self.edit_fx_tid = None
            panel.retire_if_hidden()

    def live_track(self):
        panel = self.fx_panel
        if not panel or not fx.available():
            return None
        audible = [t.id for t, c in self.project.audible() if c.notes or c.path]
        if panel.chain and panel.tid in audible:
            return panel.tid
        if audible and (self.project.has_master_fx() or (panel.tid == MASTER and panel.chain)):
            return MASTER
        return None

    def loop_changed(self, *_):
        if self.fx_panel and self.fx_panel.monitor.channel is not None:
            self.fx_panel.resume()
        elif self.playing and self.player.producer is not None:
            self.seek(self.song_tick)
