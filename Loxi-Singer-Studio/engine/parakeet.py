"""Inference-only Parakeet TDT 0.6B v2. Use the original NeMo weights and vocabulary
without requiring NeMo's training stack in the desktop Python environment.
"""

import math
import re
import tarfile

import torch
import yaml
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        for i in ("1", "2"):
            setattr(self, "norm_feed_forward" + i, nn.LayerNorm(1024))
            setattr(
                self,
                "feed_forward" + i,
                nn.ModuleDict(
                    dict(
                        linear1=nn.Linear(1024, 4096, bias=False),
                        linear2=nn.Linear(4096, 1024, bias=False),
                    )
                ),
            )
        self.norm_self_att = nn.LayerNorm(1024)
        self.self_attn = nn.Module()
        for key in ("q", "k", "v", "pos", "out"):
            setattr(self.self_attn, "linear_" + key, nn.Linear(1024, 1024, bias=False))
        self.self_attn.pos_bias_u = nn.Parameter(torch.empty(8, 128))
        self.self_attn.pos_bias_v = nn.Parameter(torch.empty(8, 128))
        self.norm_conv = nn.LayerNorm(1024)
        self.conv = nn.Module()
        self.conv.pointwise_conv1 = nn.Conv1d(1024, 2048, 1, bias=False)
        self.conv.depthwise_conv = nn.Conv1d(
            1024, 1024, 9, padding=4, groups=1024, bias=False
        )
        self.conv.batch_norm = nn.BatchNorm1d(1024)
        self.conv.pointwise_conv2 = nn.Conv1d(1024, 1024, 1, bias=False)
        self.norm_out = nn.LayerNorm(1024)

    def forward(self, x, pos, relative):
        def ff(net, y):
            return net["linear2"](F.silu(net["linear1"](y)))

        def heads(y):
            return y.reshape(-1, 8, 128).transpose(0, 1)

        x = x + 0.5 * ff(self.feed_forward1, self.norm_feed_forward1(x))
        y = self.norm_self_att(x)
        a = self.self_attn
        q, k, v = heads(a.linear_q(y)), heads(a.linear_k(y)), heads(a.linear_v(y))
        content = (q + a.pos_bias_u[:, None]) @ k.transpose(1, 2)
        loc = (q + a.pos_bias_v[:, None]) @ heads(a.linear_pos(pos)).transpose(1, 2)
        weights = ((content + loc.gather(2, relative)) / math.sqrt(128)).softmax(-1)
        x = x + a.linear_out((weights @ v).transpose(0, 1).reshape_as(x))
        c = self.conv
        z = F.glu(c.pointwise_conv1(self.norm_conv(x).transpose(1, 2)), dim=1)
        z = F.silu(c.batch_norm(c.depthwise_conv(z)))
        x = x + c.pointwise_conv2(z).transpose(1, 2)
        return self.norm_out(
            x + 0.5 * ff(self.feed_forward2, self.norm_feed_forward2(x))
        )


class Parakeet(nn.Module):
    def __init__(self, path, device):
        super().__init__()
        with tarfile.open(path) as archive:
            self.vocab = yaml.safe_load(archive.extractfile("./model_config.yaml"))[
                "joint"
            ]["vocabulary"]
            state = torch.load(
                archive.extractfile("./model_weights.ckpt"),
                map_location="cpu",
                weights_only=True,
            )
        self.register_buffer(
            "window", state.pop("preprocessor.featurizer.window").float()
        )
        self.register_buffer("fb", state.pop("preprocessor.featurizer.fb").float())
        # Build only meta tensors until the actual checkpoint is attached.
        with torch.device("meta"):
            self.encoder = nn.Module()
            pre = self.encoder.pre_encode = nn.Module()
            pre.conv = nn.Sequential(
                nn.Conv2d(1, 256, 3, 2, 1),
                nn.ReLU(),
                nn.Conv2d(256, 256, 3, 2, 1, groups=256),
                nn.Conv2d(256, 256, 1),
                nn.ReLU(),
                nn.Conv2d(256, 256, 3, 2, 1, groups=256),
                nn.Conv2d(256, 256, 1),
                nn.ReLU(),
            )
            pre.out = nn.Linear(4096, 1024)
            self.encoder.layers = nn.ModuleList(Block() for _ in range(24))
            self.decoder = nn.Module()
            pred = self.decoder.prediction = nn.Module()
            pred.embed = nn.Embedding(1025, 640)
            pred.dec_rnn = nn.Module()
            pred.dec_rnn.lstm = nn.LSTM(640, 640, 2)
            self.joint = nn.Module()
            self.joint.enc = nn.Linear(1024, 640)
            self.joint.pred = nn.Linear(640, 640)
            self.joint.joint_net = nn.Sequential(
                nn.ReLU(), nn.Identity(), nn.Linear(640, 1030)
            )
        state.update(window=self.window, fb=self.fb)
        self.load_state_dict(state, assign=True)
        self.eval().to(device=device, dtype=torch.float32)

    def encode(self, samples):
        audio = torch.as_tensor(samples, device=self.window.device)
        audio = torch.cat((audio[:1], audio[1:] - 0.97 * audio[:-1]))
        power = (
            torch.stft(audio, 512, 160, 400, self.window, return_complex=True)
            .abs()
            .square()
        )
        mel = (self.fb @ power + 2**-24).log()[:, :, : math.ceil(len(audio) / 160)]
        mel = (mel - mel.mean(-1, keepdim=True)) / (mel.std(-1, keepdim=True) + 1e-5)
        pre = self.encoder.pre_encode
        x = pre.out(pre.conv(mel.transpose(1, 2)[:, None]).transpose(1, 2).flatten(2))
        length = x.shape[1]
        axis = torch.arange(length, device=x.device)
        relative = (length - 1 + axis[None, :] - axis[:, None]).expand(8, -1, -1)
        freqs = 10000.0 ** (-torch.arange(512, device=x.device) / 512)
        angles = torch.arange(length - 1, -length, -1, device=x.device)[:, None] * freqs
        pos = torch.stack((angles.sin(), angles.cos()), -1).flatten(1)
        for layer in self.encoder.layers:
            x = layer(x, pos, relative)
        return self.joint.enc(x[0])

    @torch.inference_mode()
    def words(self, samples):
        enc = self.encode(samples)
        pred = self.decoder.prediction
        y, state = pred.dec_rnn.lstm(enc.new_zeros(1, 1, 640))
        result = []
        t = repeats = 0
        while t < len(enc):
            logits = self.joint.joint_net(enc[t] + self.joint.pred(y[0, 0]))
            token = int(logits[:1025].argmax())
            step = int(logits[1025:].argmax())
            if token != 1024:
                piece = self.vocab[token]
                text = re.sub("[^A-Za-z']", "", piece)
                if text:
                    end = (t + max(1, step)) * 0.08
                    if piece.startswith("▁") or not result:
                        result.append([t * 0.08, end, text])
                    else:
                        result[-1][1] = end
                        result[-1][2] += text
                y, state = pred.dec_rnn.lstm(
                    pred.embed.weight[token].view(1, 1, -1), state
                )
            repeats = repeats + 1 if not step else 0
            t += max(step, int(token == 1024 or repeats >= 10))
        return result
