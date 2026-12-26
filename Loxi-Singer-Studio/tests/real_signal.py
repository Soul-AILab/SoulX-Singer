"""Run with the inference Python. No model weights or audio device needed."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from cli.inference_svc import protect_pcm16
from preprocess.tools.vocal_separation.modules.bs_roformer.mel_band_roformer import sum_mask_components


def main():
    shape = (2, 2, 3, 12)
    indices = torch.tensor([0, 1, 1, 2, 2]).view(1, 1, 5, 1).expand(2, 2, 5, 12)
    masks = torch.randn(indices.shape, dtype=torch.complex64)
    reference = torch.zeros(shape, dtype=masks.dtype).scatter_add_(2, indices, masks)
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    for device in devices:
        actual = sum_mask_components(masks.to(device), indices.to(device), shape)
        torch.testing.assert_close(actual.cpu(), reference)
        print("PASS overlapping complex masks", device)

    normal = np.array([0, 0.5, -0.8], dtype=np.float32)
    np.testing.assert_array_equal(protect_pcm16(normal), normal)
    over = np.array([-1.2, 0.2, 1.1, 0], dtype=np.float32)
    np.testing.assert_allclose(protect_pcm16(over), over * (0.999 / 1.2), rtol=1e-6)
    for invalid in (np.nan, np.inf):
        with np.testing.assert_raises(ValueError):
            protect_pcm16(np.array([0.1, invalid]))
    print("PASS SVC level protection and invalid samples")


if __name__ == "__main__":
    main()
