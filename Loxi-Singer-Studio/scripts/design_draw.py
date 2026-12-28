"""Freeze or verify the V0.1 design draw. Existing draws are never regenerated."""

import hashlib
import itertools
import json
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREE = ROOT / "design/tree.json"
OUT = ROOT / "design/draw.json"


def derive(seeds):
    tree = json.loads(TREE.read_text(encoding="utf8"))
    weights = tree["weights"]
    rows = []
    for index, seed in enumerate(seeds, 1):
        if len(bytes.fromhex(seed)) != 32:
            raise ValueError("256-bit seed required")
        hashes = {
            k: hashlib.sha256(bytes.fromhex(seed) + k.encode("utf8")).hexdigest()
            for k in weights
        }
        choices = {
            k: int(h, 16) % len(tree["dimensions"][k]) for k, h in hashes.items()
        }
        rows.append(dict(id=index, seed=seed, hashes=hashes, choices=choices))

    def distance(a, b):
        return sum(v for k, v in weights.items() if a["choices"][k] != b["choices"][k])

    def rank(group):
        unique = [
            len({r["choices"][k] for r in group})
            for k in ("layout", "component", "language")
        ]
        distances = [distance(a, b) for a, b in itertools.combinations(group, 2)]
        return (
            min(unique),
            sum(unique),
            min(distances),
            sum(distances),
            len({r["choices"]["palette"] for r in group}),
        )

    combos = list(itertools.combinations(rows, 4))
    best = max(combos, key=rank)
    return dict(
        algorithm="sha256(raw 32-byte seed || UTF-8 dimension key), big-endian integer modulo branch count",
        tree_sha256=hashlib.sha256(TREE.read_bytes()).hexdigest(),
        candidates=rows,
        combinations=len(combos),
        selected=[r["id"] for r in best],
        rank=rank(best),
        pair_distances=[distance(a, b) for a, b in itertools.combinations(best, 2)],
    )


if __name__ == "__main__":
    if OUT.exists():
        saved = json.loads(OUT.read_text())
        calculated = derive([r["seed"] for r in saved["candidates"]])
        assert json.loads(json.dumps(calculated)) == saved
        print("Verified existing draw", saved["selected"], saved["rank"])
    else:
        result = derive([secrets.token_hex(32) for _ in range(12)])
        with OUT.open("x") as f:
            json.dump(result, f, indent=2)
        print("Selected", result["selected"], result["rank"])
