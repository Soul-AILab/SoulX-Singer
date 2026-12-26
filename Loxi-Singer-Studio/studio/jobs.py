import json
import os
import sys
import time
from pathlib import Path
from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal
from .models import ENGINE, home, incomplete_runtime
from .inference_env import inference_env
from .i18n import tr
from .diagnostics import raw_log, record


RETENTION = ("auto", 0, 1, 5, 10, 30, "always")


class Worker(QObject):
    progress = Signal(str)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.proc = None
        self.python = ""
        self.task = None
        self.busy = False
        self.resident = False
        self.retention = "auto"
        self.keep_mac = False
        self.idle = QTimer(self, singleShot=True, interval=90000)
        self.idle.timeout.connect(self.stop)
        self.loading = QTimer(self, singleShot=True, interval=60_000)
        self.loading.timeout.connect(self.slow_load)

    def slow_load(self):
        if self.busy:
            record("inference.slow_load", task=self.task, phase=self.phase)
            self.progress.emit(tr("加载超过 60 秒，可取消并在「设置 → 诊断报告」查看详情"))

    def configure(self, retention):
        self.retention = retention if retention in RETENTION else "auto"
        self.idle.stop()
        if not self.proc or self.busy or self.retention == "always":
            return
        if self.retention == "auto":
            if not self.resident:
                self.idle.start(600_000 if self.keep_mac else 90_000)
        else:
            self.idle.start(60_000 * self.retention)

    def submit(self, python, job):
        if self.busy:
            raise RuntimeError(tr("请等待或取消当前任务"))
        if not Path(python).is_file() or incomplete_runtime(python):
            raise ValueError(tr("请在「模型库」安装推理环境，或选择已有的 Python。"))
        self.started_at = time.monotonic()
        self.task = job.get("kind")
        record("inference.start", task=self.task, device=job.get("device"), steps=job.get("steps"),
               shift=job.get("shift"), meanflow=job.get("meanflow"))
        self.idle.stop()
        if self.proc and self.python != python:
            self.stop()
        if not self.proc:
            child = inference_env()
            self.proc = QProcess(self)
            self.python = python
            env = QProcessEnvironment()
            for key, value in child.items():
                env.insert(key, value)
            # PyInstaller may prepend its private shared-library directory.
            if "LD_LIBRARY_PATH_ORIG" in os.environ:
                env.insert("LD_LIBRARY_PATH", os.environ["LD_LIBRARY_PATH_ORIG"])
            elif getattr(sys, "frozen", False):
                env.remove("LD_LIBRARY_PATH")
            self.proc.setProcessEnvironment(env)
            self.proc.setWorkingDirectory(str(ENGINE))
            raw_log(home() / "engine.log", reset=True)
            self.proc.readyReadStandardError.connect(self.read_errors)
            self.proc.readyReadStandardOutput.connect(self.read)
            self.proc.finished.connect(self.exited)
            self.proc.errorOccurred.connect(self.process_error)
            self.proc.start(python, ["-u", str(ENGINE / "worker.py")])
        self.resident = bool(job.get("resident_models"))
        self.busy = True
        self.phase = "startup"
        self.loading.start()
        self.proc.write((json.dumps(job) + "\n").encode())

    def read_errors(self):
        proc = self.sender()
        if proc is self.proc and proc is not None:
            data = bytes(proc.readAllStandardError())
            if data:
                raw_log(home() / "engine.log", data)

    def read(self):
        while self.proc and self.proc.canReadLine():
            line = bytes(self.proc.readLine()).decode("utf8", errors="replace")
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if "loaded" in msg:
                self.loading.stop()
            if "stage" in msg:
                self.phase = msg.get("loading")
                if self.phase:
                    self.loading.start()
                else:
                    self.loading.stop()
                self.progress.emit(tr(msg["stage"]))
            if "result" in msg or "error" in msg:
                self.loading.stop()
                self.busy = False
                self.keep_mac = sys.platform == "darwin" and bool(msg.get("result", {}).get("diagnostics"))
                self.configure(self.retention)
                if "error" in msg:
                    record("inference.error", task=self.task, error=msg.get("error_type"),
                           location=msg.get("location"))
                    self.failed.emit(msg["error"])
                else:
                    result = dict(msg["result"], seconds=msg["seconds"])
                    if result.get("diagnostics"):
                        result["elapsed"] = time.monotonic() - self.started_at
                    info = result.get("diagnostics") or result
                    record("inference.done", task=self.task, seconds=msg["seconds"],
                           device=info.get("device"), mps_fp16=info.get("mps_fp16"),
                           precision_fallback=info.get("precision_fallback"),
                           cached=result.get("cache_hits"))
                    self.finished.emit(result)

    def process_error(self, err):
        if err == QProcess.FailedToStart:
            self.exited()

    def exited(self, *args):
        if not self.proc or self.sender() != self.proc:
            return
        old = self.proc
        self.read_errors()
        self.read()
        if self.proc is not old:  # A result handler may already have stopped this process.
            return
        self.proc = None
        self.resident = False
        self.idle.stop()
        self.loading.stop()
        old.deleteLater()
        if self.busy:
            self.busy = False
            record("inference.exit", task=self.task, code=old.exitCode())
            self.failed.emit(
                tr("推理进程已退出，请在模型库检查环境。日志：")
                + str(home() / "engine.log")
            )

    def stop(self):
        if self.busy:
            record("inference.cancel", task=self.task)
        self.idle.stop()
        self.busy = False
        self.resident = False
        self.loading.stop()
        proc, self.proc = self.proc, None
        if proc:
            proc.kill()
            proc.waitForFinished(2500)
            proc.deleteLater()
