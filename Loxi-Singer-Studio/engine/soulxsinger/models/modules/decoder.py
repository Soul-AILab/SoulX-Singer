import torch
import torch.nn as nn

from soulxsinger.models.modules.flow_matching import FlowMatchingTransformer
from soulxsinger.models.weight_only import configure_precision


class CFMDecoder(nn.Module):
    def __init__(self, config):
        super(CFMDecoder, self).__init__()
        self.model = FlowMatchingTransformer(cfg=config, **config)
        self.cfg_batch = bool(getattr(config, "cfg_batch", False))

    def forward(self, mel, x_mask, decoder_inp, is_prompt):
        outputs = self.model(mel, x_mask, decoder_inp, is_prompt)

        noise, x, flow_pred, final_mask, prompt_len = outputs["output"]
        return noise, x, flow_pred, final_mask, prompt_len

    def reverse_diffusion(self, pt_mel, pt_decoder_inp, gt_decoder_inp, n_timesteps=32, cfg=1):
        diffusion_cond = torch.cat([pt_decoder_inp, gt_decoder_inp], dim=1)
        diffusion_cond_emb = self.model.cond_emb(diffusion_cond)
        diffusion_prompt = pt_mel

        generated = self.model.reverse_diffusion(
            diffusion_cond_emb,
            diffusion_prompt,
            n_timesteps=n_timesteps,
            cfg=cfg,
            cfg_batch=bool(getattr(self, "cfg_batch", False)),
        )
        return generated


def decode_mel(singer, prompt_mel, prompt, target, n_steps, cfg, mps_fp16=False):
    """Share the Apple mixed-precision boundary between synthesis and conversion."""
    def decode():
        return singer.cfm_decoder.reverse_diffusion(
            prompt_mel, prompt, target, n_timesteps=n_steps, cfg=cfg
        )

    # Preserve the existing CUDA/HIP context. Original CFM checkpoints stay FP32.
    if not (mps_fp16 and prompt_mel.device.type == "mps" and singer.meanflow):
        return decode()
    with torch.autocast("mps", dtype=torch.float16):
        if not torch.is_autocast_enabled("mps"):
            raise RuntimeError("MPS autocast is unavailable")
        mel = decode()
    # Both vocoders expect FP32 on Apple Silicon.
    return mel.float()


def load_singer_weights(model, path, device="cpu", use_fp16=False, progress=None):
    """Load both original CFM and single-file interval-conditioned checkpoints."""
    # CPU keeps its tensors for the whole session. Read them once into owned
    # storage so Windows can replace or move the file while the model is hot.
    mmap = torch.device(device).type != "cpu"
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    except RuntimeError as exc:
        if not mmap or "mmap" not in str(exc):
            raise
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["state_dict"]
    model.meanflow = "cfm_decoder.model.diff_estimator.interval.weight" in state
    if model.meanflow:
        dit = model.cfm_decoder.model.diff_estimator
        dim = dit.diff_step_embedding.dim
        dit.interval = nn.Linear(dim, dim, bias=False)
    # Select dtypes on the empty decoder first. Keep the original FP32
    # rounding step for older checkpoints, then move one tensor at a time.
    # assign=True would otherwise inherit checkpoint dtypes and mmap lifetime.
    configure_precision(model, device, use_fp16)
    if progress:
        progress("device")
    for key, target in model.state_dict().items():
        if key in state:
            value = state[key]
            if target.dtype == torch.float16:
                # Cast on the GPU so the host allocator need not retain a
                # second set of half-sized pages alongside the mapped weights.
                state[key] = value.float().to(device).half()
            else:
                state[key] = value.to(device=device, dtype=target.dtype)
    model.load_state_dict(state, strict=True, assign=True)
    # Move generated (non-persistent) buffers such as inv_freq too.
    model.to(device)
