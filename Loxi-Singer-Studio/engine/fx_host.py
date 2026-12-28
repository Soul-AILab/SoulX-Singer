"""Isolated VST3 worker. Never import native plugins in the editor."""

import base64
import json
import os
import queue
import threading
from pathlib import Path
import sys

if __name__ == "__main__" and sys.argv[1:2] == ["--addon"]:
    sys.path.insert(0, sys.argv[2])
    del sys.argv[1:3]

# Native plugins may print arbitrary diagnostics. Keep the live protocol on
# its own descriptor so plugin stdout cannot corrupt the audio stream.
if __name__ == "__main__" and sys.argv[1:] == ["--live"]:
    pipe = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)

import numpy as np
import pedalboard as pb


def load(path, name):
    plugin = pb.load_plugin(path, plugin_name=name)
    if plugin.is_instrument:
        raise ValueError("仅支持音频效果器")
    return plugin


def scan(path):
    found = []
    for name in pb.VST3Plugin.get_plugin_names_for_file(path):
        try:
            plugin = load(path, name)
        except (ValueError, ImportError):
            continue
        defaults = {key: float(p.raw_value) for key, p in plugin.parameters.items()}
        found.append(dict(name=name, defaults=defaults))
    if not found:
        raise ValueError("没有可加载的 VST3 音频效果器")
    return found


def restore(row):
    plugin = load(row["path"], row["name"])
    if row.get("state"):
        plugin.raw_state = base64.b64decode(row["state"], validate=True)
    params = plugin.parameters
    for key, value in row["params"].items():
        if key in ("buffer_size_frames", "sample_rate_frames"):
            continue
        if key in params and abs(params[key].raw_value - value) > 1e-6:
            params[key].raw_value = value
    return plugin


def process(folder, chain, rate):
    data = np.load(folder / "in.npy", allow_pickle=False)
    plugins = [restore(row) for row in chain]
    samples = pb.Pedalboard(plugins)(data.T.copy(), rate, buffer_size=2048)
    np.save(folder / "out.npy", samples.T, allow_pickle=False)
    return True


def send(**message):
    pipe.write(json.dumps(message, allow_nan=False).encode() + b"\n")
    pipe.flush()


def x11_setup():
    # Some Linux hosts have no active window when JUCE probes X properties.
    # Ignore only BadWindow for the null XID, delegate other failures.
    import ctypes as c

    class XError(c.Structure):
        _fields_ = [
            ("type", c.c_int),
            ("display", c.c_void_p),
            ("resource", c.c_ulong),
            ("serial", c.c_ulong),
            ("error", c.c_ubyte),
            ("request", c.c_ubyte),
        ]

    x11 = c.CDLL("libX11.so.6")
    x11.XInitThreads()
    callback = c.CFUNCTYPE(c.c_int, c.c_void_p, c.POINTER(XError))
    x11.XSetErrorHandler.restype = callback

    @callback
    def handler(display, error):
        e = error.contents
        if e.error == 3 and e.resource == 0:
            return 0
        return previous(display, error) if previous else 0

    previous = x11.XSetErrorHandler(handler)
    return handler


# Pedalboard owns a separate top-level window. When the user returns to Studio,
# raise only this worker's editor, without taking keyboard focus from the DAW
# or setting a system-wide always-on-top flag.
def recover_win_editor(stop):
    """Find our JUCE editor after creation. Preserve valid negative monitor positions."""
    import ctypes as c
    from ctypes import wintypes as wt

    class MonitorInfo(c.Structure):
        _fields_ = [("cbSize", wt.DWORD), ("screen", wt.RECT),
                    ("work", wt.RECT), ("flags", wt.DWORD)]

    user = c.windll.user32
    user.MonitorFromWindow.restype = wt.HANDLE
    found = False

    @c.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def visit(hwnd, _):
        nonlocal found
        h = wt.HWND(hwnd)
        pid = wt.DWORD()
        user.GetWindowThreadProcessId(h, c.byref(pid))
        if pid.value != os.getpid() or not user.IsWindowVisible(h) or user.IsIconic(h):
            return True
        name = c.create_unicode_buffer(128)
        user.GetClassNameW(h, name, len(name))
        if not name.value.startswith("JUCE_") or not user.GetWindowLongW(h, -16) & 0x00C00000:
            return True
        rect = wt.RECT()
        info = MonitorInfo()
        info.cbSize = c.sizeof(info)
        monitor = wt.HANDLE(user.MonitorFromWindow(h, 2))
        if not user.GetMonitorInfoW(monitor, c.byref(info)) or not user.GetWindowRect(h, c.byref(rect)):
            return True
        work = info.work
        if rect.right - rect.left < 120 or rect.bottom - rect.top < 60:
            return True
        if (rect.top < work.top or rect.top + 40 > work.bottom or
                rect.right < work.left + 120 or rect.left > work.right - 120):
            x = max(work.left, (work.left + work.right - (rect.right - rect.left)) // 2)
            y = max(work.top, (work.top + work.bottom - (rect.bottom - rect.top)) // 2)
            # NOSIZE | NOZORDER | NOACTIVATE | ASYNCWINDOWPOS
            user.SetWindowPos(h, None, x, y, 0, 0, 0x4015)
        found = True
        return False

    for _ in range(40):
        if stop.wait(.1):
            return
        user.EnumWindows(visit, 0)
        if found:
            return


def raise_editor():
    import ctypes as c

    if sys.platform == "darwin":
        mac_front()
    elif os.name == "nt":
        user = c.windll.user32

        @c.WINFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p)
        def show(window, _):
            pid = c.c_ulong()
            handle = c.c_void_p(window)
            user.GetWindowThreadProcessId(handle, c.byref(pid))
            if pid.value == os.getpid() and user.IsWindowVisible(handle):
                user.SetWindowPos(
                    handle, 0, 0, 0, 0, 0, 0x13
                )  # NOSIZE | NOMOVE | NOACTIVATE
            return 1

        user.EnumWindows(show, 0)
    elif sys.platform.startswith("linux"):
        x11_front()


def mac_front():
    # AppKit window access must be dispatched to the process main thread.
    import ctypes as c

    global front_callback
    ptr = c.c_void_p
    lib = c.CDLL(None)
    objc = c.CDLL("/usr/lib/libobjc.A.dylib")
    objc.sel_registerName.restype = ptr
    objc.objc_getClass.restype = ptr

    def call(receiver, selector, result=ptr, *args):
        fn = c.CFUNCTYPE(result, ptr, ptr, *([c.c_ulong] * len(args)))(
            ("objc_msgSend", objc)
        )
        return fn(receiver, objc.sel_registerName(selector), *args)

    if front_callback is None:

        @c.CFUNCTYPE(None, ptr)
        def show(_):
            app = call(objc.objc_getClass(b"NSApplication"), b"sharedApplication")
            windows = call(app, b"windows")
            for i in reversed(range(call(windows, b"count", c.c_ulong))):
                window = call(windows, b"objectAtIndex:", ptr, i)
                if call(window, b"isVisible", c.c_bool):
                    call(window, b"orderFrontRegardless", None)

        front_callback = show
    main = c.c_char.in_dll(lib, "_dispatch_main_q")
    lib.dispatch_async_f(c.byref(main), None, front_callback)


front_callback = None


def x11_front():
    import ctypes as c

    x = c.CDLL("libX11.so.6")
    x.XOpenDisplay.restype = c.c_void_p
    display = c.c_void_p(x.XOpenDisplay(None))
    if not display:
        return

    def values(window, prop):
        atom = x.XInternAtom(display, prop, 1)
        data = c.POINTER(c.c_ulong)()
        kind, size, n, left = c.c_ulong(), c.c_int(), c.c_ulong(), c.c_ulong()
        if not atom or x.XGetWindowProperty(
            display,
            c.c_ulong(window),
            atom,
            0,
            4096,
            0,
            0,
            c.byref(kind),
            c.byref(size),
            c.byref(n),
            c.byref(left),
            c.byref(data),
        ):
            return []
        try:
            return data[: n.value] if size.value == 32 and data else []
        finally:
            if data:
                x.XFree(data)

    try:
        root = x.XDefaultRootWindow(display)
        for window in values(root, b"_NET_CLIENT_LIST"):
            if values(window, b"_NET_WM_PID") != [os.getpid()]:
                continue
            # Reparenting window managers stack the frame, not the client.
            frame = c.c_ulong(window)
            parent, tree_root = c.c_ulong(), c.c_ulong()
            children = c.POINTER(c.c_ulong)()
            count = c.c_uint()
            while x.XQueryTree(
                display,
                frame,
                c.byref(tree_root),
                c.byref(parent),
                c.byref(children),
                c.byref(count),
            ):
                if children:
                    x.XFree(children)
                if parent.value in (0, root):
                    break
                frame = c.c_ulong(parent.value)
            x.XRaiseWindow(display, frame)
    finally:
        x.XCloseDisplay(display)


def run_inserts(plugins, indices, block, rate):
    for i in indices:
        plugin = plugins[i]
        if plugin is None:
            raise ValueError("效果器未安装")
        if not block.shape[1]:
            break
        block = plugin(block, rate, buffer_size=1024, reset=False)
    return block


class AlignedRack:
    """Only release complete blocks. Dry backing waits for the corresponding wet samples."""

    def __init__(self, plugins, rate):
        from collections import deque
        self.plugins = plugins
        self.rate = rate
        self.mix = deque()
        self.track = self.output = np.empty((2, 0), dtype=np.float32)
        self.skip = self.deficit = 0

    def process(self, block, msg):
        n = block.shape[1]
        if msg.get("prime"):
            history = np.frombuffer(base64.b64decode(msg["prime"]), "<f4").reshape(-1, 2).T.copy()
            wet = run_inserts(self.plugins, msg["active"], history, self.rate)
            self.skip = max(0, history.shape[1] - wet.shape[1])
        wet = run_inserts(self.plugins, msg["active"], block, self.rate)
        if self.skip:
            discard = min(self.skip, wet.shape[1])
            wet = wet[:, discard:]
            self.skip -= discard
        if msg.get("post"):
            self.mix.append(msg)
            self.track = np.concatenate((self.track, wet), axis=1)
            if self.track.shape[1] >= n:
                row = self.mix.popleft()
                if "gain" in row:
                    gains = np.asarray(row["gain"], dtype=np.float32).reshape(-1, 1)
                else:
                    gains = np.frombuffer(base64.b64decode(row["gains"]), "<f4").reshape(-1, 2).T
                backing = np.frombuffer(base64.b64decode(row["mix"]), "<f4").reshape(-1, 2).T
                bus = self.track[:, :n] * gains + backing
                self.track = self.track[:, n:]
                wet = run_inserts(self.plugins, row["post"], bus, self.rate)
            else:
                wet = self.track[:, :0]
        self.output = np.concatenate((self.output, wet), axis=1)
        if self.output.shape[1] < n:
            self.deficit += n
            if self.deficit > 2 * self.rate:
                raise ValueError("Plug-in latency exceeds playback buffer")
            return None
        out = self.output[:, :n]
        self.output = self.output[:, n:]
        return out


def live():
    if sys.platform.startswith("linux") and os.environ.get("DISPLAY"):
        global x_handler
        x_handler = x11_setup()
    request = json.loads(sys.stdin.buffer.readline())
    rate = request["rate"]
    plugins = [restore(row) if row else None for row in request["chain"]]
    commands = queue.Queue()
    close = threading.Event()
    lock = threading.Lock()
    # Establish the sample rate and channel layout before opening a native UI.
    for plugin in plugins:
        if plugin is not None:
            plugin(
                np.zeros((2, 1024), dtype=np.float32),
                rate,
                buffer_size=1024,
                reset=False,
            )

    def audio_loop():
        sequence = None
        try:
            for line in sys.stdin.buffer:
                msg = json.loads(line)
                if "open" in msg:
                    close.clear()
                    commands.put(msg["open"])
                elif "front" in msg:
                    try:
                        raise_editor()
                    except (AttributeError, OSError, ValueError):
                        pass
                elif "close" in msg:
                    close.set()
                elif "param" in msg:
                    index, key, value = msg["param"]
                    with lock:
                        plugins[index].parameters[key].raw_value = value
                elif "audio" in msg:
                    block = (
                        np.frombuffer(base64.b64decode(msg["audio"]), "<f4")
                        .reshape(-1, 2)
                        .T.copy()
                    )
                    with lock:
                        # A warm rack keeps its instance and parameters, never
                        # delay/reverb from the previous transport position.
                        if sequence != msg["seq"]:
                            for plugin in plugins:
                                if plugin is not None:
                                    plugin.reset()
                            sequence = msg["seq"]
                            rack = AlignedRack(plugins, rate)
                        block = rack.process(block, msg)
                    if block is None:
                        send(more=True, seq=sequence)
                        continue
                    send(
                        audio=base64.b64encode(
                            block.T.astype("<f4", copy=False).tobytes()
                        ).decode(),
                        seq=msg["seq"],
                    )
                elif "stop" in msg:
                    break
        except Exception as exc:
            send(error=str(exc))
        finally:
            close.set()
            commands.put(None)

    thread = threading.Thread(target=audio_loop)
    thread.start()
    send(ready=True)
    # JUCE requires the process main thread, especially on macOS. show_editor
    # pumps the native event loop while the audio thread uses the same instance.
    while (index := commands.get()) is not None:
        plugin = plugins[index]
        try:
            if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
                raise RuntimeError("请在 X11 或 XWayland 桌面打开")
            positioning = threading.Event()
            if os.name == "nt":
                threading.Thread(target=recover_win_editor, args=(positioning,), daemon=True).start()
            try:
                plugin.show_editor(close)
            finally:
                positioning.set()
            with lock:
                values = {
                    k: min(1.0, max(0.0, float(p.raw_value)))
                    for k, p in plugin.parameters.items()
                    if k not in ("buffer_size_frames", "sample_rate_frames")
                }
                try:
                    state = base64.b64encode(plugin.raw_state).decode()
                except Exception:
                    # Some plugins expose parameters without a serializable state.
                    state = ""
            send(
                closed=index,
                params=values,
                state=state if len(state) <= 8 * 1024**2 else "",
            )
        except Exception as exc:
            send(closed=index, warning=str(exc))
    thread.join()


if __name__ == "__main__":
    if sys.argv[1] == "--live":
        live()
    else:
        folder = Path(sys.argv[1])
        request = json.loads((folder / "in.json").read_text(encoding="utf8"))
        if "scan" in request:
            result = scan(request["scan"])
        elif "chain" in request:
            result = process(folder, **request)
        else:
            result = pb.__version__
        (folder / "out.json").write_text(
            json.dumps(result, allow_nan=False), encoding="utf8"
        )
