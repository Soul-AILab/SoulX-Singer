"""Inference-only adapter for the SoulX-Singer ROSVOT checkpoint."""

from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from .modules.pe.rmvpe.inference import RMVPE
from .modules.rosvot.rosvot import MidiExtractor
from .utils.audio.mel import MelNet
from .utils.audio.pitch_utils import denorm_f0, f0_to_coarse, norm_interp_f0


def _load(cls, weights, config, device, **overrides):
    hp = yaml.safe_load(Path(config).read_text(encoding="utf8"))
    hp.update(overrides)
    model = cls(hp)
    state = torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
    if "model" in state:
        state = state["model"]
    else:
        state = {k[6:]: v for k, v in state.items() if k.startswith("model.")}
    model.load_state_dict(state)
    return model.eval().to(device), hp


class NoteTranscriber(nn.Module):
    """One resident network group. The internal pitch encoder is specific to ROSVOT."""

    def __init__(self, paths, device):
        super().__init__()
        note, config, pitch = paths
        self.device = torch.device(device)
        self.notes, self.hp = _load(
            MidiExtractor, note, config, self.device, note_bd_threshold=0.85
        )
        self.mel = MelNet(self.hp, device=self.device)
        self.pe = RMVPE(pitch, device=self.device)
        self.pitch_net = self.pe.model

    @torch.inference_mode()
    def predict(self, samples, boundaries):
        """Return intervals, pitches and word indices. ASR boundaries are in seconds."""
        hp = self.hp
        rate, hop, multiple = (
            hp["audio_sample_rate"],
            hp["hop_size"],
            hp["frames_multiple"],
        )
        frames = (len(samples) + hop - 1) // hop
        size = (frames + multiple - 1) // multiple * multiple
        if not frames or size > hp["max_frames"]:
            raise ValueError("ROSVOT 输入片段长度超出范围")
        audio = torch.as_tensor(samples, device=self.device).float()[None]
        audio = F.pad(audio, (0, size * hop - len(samples)))
        f0, _ = self.pe.get_pitch_batch(
            audio, rate, hop, [frames], fmin=hp["f0_min"], fmax=hp["f0_max"]
        )
        contour, uv = norm_interp_f0(f0[0])

        def padded(x):
            return F.pad(
                torch.as_tensor(x, device=self.device, dtype=torch.float32),
                (0, size - frames),
            )[None]

        uv = padded(uv).long()
        pitch = f0_to_coarse(denorm_f0(padded(contour), uv))
        mel = self.mel(audio)[:, :size]
        mel[:, frames:] = 0
        inputs = dict(
            pitch=pitch, uv=uv, non_padding=mel.abs().sum(-1) > 0, train=False
        )
        word_bd = torch.zeros_like(uv)
        for sec in boundaries:
            idx = round(sec * rate / hop)
            if 0 < idx < frames - 1:
                word_bd[0, idx] = 1
        result = self.notes(
            mel=mel[:, :, : hp["use_mel_bins"]], word_bd=word_bd, **inputs
        )
        starts = np.flatnonzero(result["note_bd_pred"][0, :frames].cpu().numpy())
        edges = [0, *starts.tolist(), frames]
        words = word_bd[0, :frames].cpu().numpy().cumsum()
        pitches = result["note_pred"][0].tolist()
        return [
            (a * hop / rate, min(b * hop, len(samples)) / rate, p, int(words[a]))
            for a, b, p in zip(edges, edges[1:], pitches)
        ]
