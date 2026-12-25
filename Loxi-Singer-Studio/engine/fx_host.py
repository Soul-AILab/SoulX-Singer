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


def run_inserts(plugins, indices, block, rate, *, check_latency=False):
    for i in indices:
        plugin = plugins[i]
        if plugin is None:
            raise ValueError("效果器未安装")
        wet = plugin(block, rate, buffer_size=1024, reset=False)
        # Latency-inducing plugins can return a short first block.
        if wet.shape[1] < block.shape[1]:
            if check_latency:
                raise ValueError("Plug-in requires latency compensation")
            wet = np.pad(wet, ((0, 0), (block.shape[1] - wet.shape[1], 0)))
        block = wet
    return block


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
                        if sequence is not None and sequence != msg["seq"]:
                            for plugin in plugins:
                                if plugin is not None:
                                    plugin.reset()
                        sequence = msg["seq"]
                        check = msg.get("check_latency", False)
                        if msg.get("prime"):
                            history = np.frombuffer(base64.b64decode(msg["prime"]), "<f4").reshape(-1, 2).T.copy()
                            run_inserts(plugins, msg["active"], history, rate, check_latency=check)
                        block = run_inserts(plugins, msg["active"], block, rate, check_latency=check)
                        if msg.get("post"):
                            if "gain" in msg:
                                gains = np.asarray(msg["gain"], dtype=np.float32).reshape(-1, 1)
                            else:
                                gains = np.frombuffer(base64.b64decode(msg["gains"]), "<f4").reshape(-1, 2).T
                            backing = np.frombuffer(base64.b64decode(msg["mix"]), "<f4").reshape(-1, 2).T
                            block = run_inserts(plugins, msg["post"], block * gains + backing, rate)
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
            plugin.show_editor(close)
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
