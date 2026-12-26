"""Opt-in updates for the public SVC checkpoint. Never resolve main for file bytes."""

import json
from pathlib import Path
import re

_REPO = "Soul-AILab/SoulX-Singer"
_API = f"https://huggingface.co/api/models/{_REPO}/revision/main?blobs=true"
_NAME = "model-svc-mf.pt"
_LIMIT = 1024 * 1024


def spec(revision, sha256, size):
    # Never use a path or download URL supplied by a response or a local marker.
    if (not re.fullmatch("[0-9a-f]{40}", revision)
            or not re.fullmatch("[0-9a-f]{64}", sha256)
            or type(size) is not int or not 0 < size <= 6 * 1024**3):
        raise ValueError("Invalid SVC checkpoint metadata")
    return dict(revision=revision, sha256=sha256, size=size,
                name=f"svc-{sha256}.pt",
                url=f"https://huggingface.co/{_REPO}/resolve/{revision}/{_NAME}")


def latest(open_download):
    # Only the official repo supplies hashes, even in automatic mirror mode.
    with open_download(_API, timeout=10) as response:
        body = response.read(_LIMIT + 1)
        if len(body) > _LIMIT:
            raise ValueError("SVC metadata too large")
        data = json.loads(body)
    if data["id"] != _REPO:
        raise ValueError("Unexpected model repository")
    entry, = (f for f in data["siblings"] if f["rfilename"] == _NAME)
    if entry["size"] != entry["lfs"]["size"]:
        raise ValueError("Inconsistent SVC file size")
    return spec(data["sha"], entry["lfs"]["sha256"], entry["size"])


def active(folder, default):
    try:
        data = json.loads((Path(folder) / "active.json").read_text(encoding="utf8"))
        return spec(data["revision"], data["sha256"], data["size"])
    except (OSError, ValueError, KeyError, TypeError):
        return default


# Inference Python only. Fingerprint of sorted (state_dict key, shape) pairs
# from the shipped catalog's cf49f10 model-svc-mf.pt, independent of its values.
# Read tensor metadata without allocating the full model or touching a GPU.
CHECK_LAYOUT = """
import hashlib, json, sys, torch
state = torch.load(sys.argv[1], map_location="meta", weights_only=True, mmap=True)["state_dict"]
layout = sorted((key, list(tensor.shape)) for key, tensor in state.items())
if hashlib.sha256(json.dumps(layout).encode()).hexdigest() != "7e8bf19df14e821cbedc9fb08ba5c57ff88243a2c82f3e239522cebd81d90e99":
    raise ValueError("Incompatible SVC checkpoint")
"""
