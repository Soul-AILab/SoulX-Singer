"""Run in the inference environment. The portable desktop does not include torch."""
from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "requires the Studio inference environment")
class SingerPrecision(unittest.TestCase):
    def block(self):
        from engine.soulxsinger.models.modules.llama import LlamaConfig, LlamaNARDecoderLayer

        cfg = LlamaConfig(hidden_size=128, num_attention_heads=2, intermediate_size=192,
                          attn_implementation="sdpa")
        return LlamaNARDecoderLayer(cfg, 0).eval()

    def test_empty_decoder_restores_buffers_and_strict_cpu_weights(self):
        import tempfile
        from pathlib import Path
        import sys
        import torch
        from unittest.mock import patch
        from accelerate import init_empty_weights
        from torch import nn

        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "engine"), *sys.path]):
            from soulxsinger.models.modules.decoder import load_singer_weights

        def small_model():
            model = nn.Module()
            model.layer = self.block()
            return model

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            original = small_model()
            state = original.state_dict()
            state["layer.self_attn.q_proj.weight"] = state["layer.self_attn.q_proj.weight"].half()
            torch.save({"state_dict": state}, path)
            with init_empty_weights(include_buffers=False):
                model = small_model()
            self.assertTrue(next(model.parameters()).is_meta)
            load_singer_weights(model, path, "cpu", True)
            self.assertFalse(model.use_fp16)
            self.assertFalse(model.meanflow)
            for key, value in model.state_dict().items():
                self.assertEqual(value.dtype, torch.float32)
                self.assertTrue(torch.equal(value, state[key].float()))
            self.assertTrue(torch.equal(model.layer.self_attn.rotary_emb.inv_freq,
                                        original.layer.self_attn.rotary_emb.inv_freq))
            state.pop("layer.self_attn.q_proj.weight")
            torch.save({"state_dict": state}, path)
            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                load_singer_weights(model, path)

    def test_long_rope_preserves_frequencies_and_adjacent_frames(self):
        import torch

        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        if torch.backends.mps.is_available():
            devices.append("mps")
        for device in devices:
            for dtype in (torch.float16, torch.bfloat16):
                if device == "mps" and dtype == torch.bfloat16:
                    continue
                with self.subTest(device=device, dtype=dtype):
                    rope = self.block().self_attn.rotary_emb
                    inv = rope.inv_freq.clone()
                    ids = torch.arange(6000)[None]
                    rope.to(device=device, dtype=dtype)
                    self.assertTrue(torch.equal(inv, rope.inv_freq.cpu()))
                    x = torch.zeros(1, dtype=dtype, device=device)
                    with torch.autocast(device, dtype=dtype):
                        cos, sin = rope(x, ids.to(device))
                    expected = ids.float().unsqueeze(-1) * inv
                    actual = torch.cat((cos, sin), dim=-1).float().cpu()
                    self.assertTrue((actual.diff(dim=1).abs().sum(-1) > 0).all())
                    torch.testing.assert_close(cos.cpu().float(), expected.cos().repeat(1, 1, 2),
                                               atol=0.003, rtol=0.001)

    def test_selective_half_requires_cuda_and_meanflow_weights(self):
        from types import SimpleNamespace
        import torch
        from engine.soulxsinger.models.weight_only import configure_precision, projections

        for mf, device, requested in [(False, "cuda", True), (True, "cpu", True),
                                      (True, "mps", True), (True, "cuda", False),
                                      (True, "cuda:0", True)]:
            with self.subTest(mf=mf, device=device, requested=requested):
                def linear():
                    return torch.nn.Linear(2, 2)

                block = self.block()
                dit = SimpleNamespace(layers=[block], cond_mlp=linear(), mel_mlp=linear(),
                                      mel_out_mlp=linear(), interval=linear())
                decoder = SimpleNamespace(cond_emb=linear(), diff_estimator=dit)
                vocoder = SimpleNamespace(backbone=linear(), head=linear())
                model = SimpleNamespace(meanflow=mf, cfm_decoder=SimpleNamespace(model=decoder),
                                        vocoder=SimpleNamespace(model=vocoder))
                configure_precision(model, device, requested)
                expected = mf and requested and device.startswith("cuda")
                self.assertEqual(model.use_fp16, expected)
                layers = list(projections(dit.layers))
                self.assertEqual(len(layers), 7)
                for _, module, name in layers:
                    self.assertEqual(getattr(module, name).weight.dtype,
                                     torch.float16 if expected else torch.float32)
                for module in (block.input_layernorm.to_weight, block.post_attention_layernorm.to_weight,
                               dit.interval, vocoder.head):
                    self.assertEqual(module.weight.dtype, torch.float32)

    def test_svc_reassembles_every_sample_and_preserves_shift(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import patch
        import sys
        from pathlib import Path
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "engine"), *sys.path]):
            from soulxsinger.models.soulxsinger_svc import SoulXSingerSVC

        def passthrough(**kwargs):
            self.assertEqual(kwargs["pitch_shift"], 12)
            x = kwargs["gt_wav"]
            self.assertLessEqual(x.shape[-1], 720000)
            self.assertEqual(kwargs["gt_f0"].shape[-1], (x.shape[-1] + 479) // 480)
            return x[0]

        stub = SimpleNamespace(audio_cfg=SimpleNamespace(sample_rate=24000, hop_size=480),
                               infer_segment=passthrough, mel=lambda x: x,
                               whisper_encoder=SimpleNamespace(encode=lambda x, sr: x))
        for size in (719999, 720000, 720001, 722400, 724320, 1440049, 2162400):
            with self.subTest(samples=size):
                indices = torch.arange(1, size + 1, dtype=torch.float32)[None]
                pitch = torch.ones(1, size // 480)
                result, shift = SoulXSingerSVC.infer(stub, indices[:, :480], indices,
                                                    pitch[:, :1], pitch, pitch_shift=12)
                self.assertTrue(torch.equal(result, indices))
                self.assertEqual(shift, 12)

    def test_svc_short_prompt_f0_pads_time_axis(self):
        from types import SimpleNamespace
        import sys
        from pathlib import Path
        from unittest.mock import patch
        import torch
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "engine"), *sys.path]):
            from soulxsinger.models.soulxsinger_svc import SoulXSingerSVC
        stub = SimpleNamespace(f0_to_coarse=SoulXSingerSVC.f0_to_coarse,
                               f0_encoder=lambda f: f.unsqueeze(-1),
                               whisper_encoder=SimpleNamespace(encode=lambda x, sr: torch.ones(1, 4, 1)),
                               audio_cfg=SimpleNamespace(sample_rate=24000),
                               cfm_decoder=SimpleNamespace(reverse_diffusion=lambda p, a, b, **kw: b),
                               vocoder=lambda x: x)
        result = SoulXSingerSVC.infer_segment(stub, torch.zeros(1, 6, 1), torch.ones(1, 6, 1),
                                               torch.zeros(1, 4), torch.ones(1, 5), torch.ones(1, 4))
        self.assertEqual(result.shape, (4,))

    def test_mps_scope_for_short_and_segmented_conversion(self):
        from contextlib import contextmanager
        import sys
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "engine"), *sys.path]):
            from soulxsinger.models.soulxsinger_svc import SoulXSingerSVC

        active = False
        calls = []

        @contextmanager
        def autocast(device, dtype):
            nonlocal active
            self.assertEqual((device, dtype), ("mps", torch.float16))
            active = True
            try:
                yield
            finally:
                active = False

        def encode(x, sr):
            self.assertFalse(active)
            self.assertEqual(x.dtype, torch.float32)
            calls.append("whisper")
            return torch.zeros(1, x.size(1) // 480, 1)

        def diffuse(prompt, a, b, **kw):
            self.assertEqual(active, requested and mf)
            self.assertEqual(b.dtype, torch.float32)
            calls.append("dit")
            return b.half() if active else b

        def vocoder(x):
            self.assertFalse(active)
            self.assertEqual(x.dtype, torch.float32)
            calls.append("vocoder")
            return torch.zeros(1, 1, x.size(2) * 480)

        # Emulate only the MPS context and prompt device, exercise the actual
        # slicing, conditioning, decoder boundary and reassembly on CPU.
        stub = SimpleNamespace(
            audio_cfg=SimpleNamespace(sample_rate=24000, hop_size=480),
            mel=lambda x: SimpleNamespace(device=torch.device("mps"), shape=(1, 5, 128)),
            whisper_encoder=SimpleNamespace(encode=encode),
            f0_to_coarse=SoulXSingerSVC.f0_to_coarse, f0_encoder=lambda f: f.float().unsqueeze(-1),
            cfm_decoder=SimpleNamespace(reverse_diffusion=diffuse), vocoder=vocoder,
        )
        stub.infer_segment = SoulXSingerSVC.infer_segment.__get__(stub)
        with patch.object(torch, "autocast", autocast), \
                patch.object(torch, "is_autocast_enabled", lambda device: active and device == "mps"):
            for mf, requested in ((True, True), (True, False), (False, True)):
                stub.meanflow = mf
                for frames in (400, 3100):
                    calls.clear()
                    wav = torch.zeros(1, frames * 480)
                    f0 = torch.full((1, frames), 220.0)
                    SoulXSingerSVC.infer(stub, wav[:, :2400], wav, f0[:, :5], f0,
                                         mps_fp16=requested, pitch_shift=12)
                    windows = calls.count("dit")
                    self.assertGreaterEqual(windows, 2 if frames > 1500 else 1)
                    self.assertEqual(calls, ["whisper"] + ["whisper", "dit", "vocoder"] * windows)
