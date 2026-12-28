"""Exclusive temporary files next to their destination for atomic replacement."""
import os
from pathlib import Path
import uuid


def new_file(directory, *, suffix="", text=False):
    # On Windows tempfile can retry permission failures as name collisions
    # when an ACL denies creation despite os.access reporting write access.
    # Use one unguessable name, fail fast, and let the caller clean up/replace.
    path = Path(directory) / (".loxi-" + uuid.uuid4().hex + suffix)
    return open(path, "x" if text else "xb", encoding="utf8" if text else None,
                opener=lambda name, flags: os.open(name, flags, 0o600))
