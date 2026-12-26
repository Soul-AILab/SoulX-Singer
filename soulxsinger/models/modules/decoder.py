import torch
import torch.nn as nn

from soulxsinger.models.modules.flow_matching import FlowMatchingTransformer

MEANFLOW_INTERVAL_KEY = "cfm_decoder.model.diff_estimator.interval.weight"


def load_singer_weights(model, path):
    """Load original CFM or MeanFlow single-file checkpoints.

    MeanFlow adds one ``interval`` Linear(dim, dim, bias=False) layer to the
    diffusion estimator. Detect it from the state dict before loading so both
    checkpoint generations work with strict=True.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise KeyError(
            f"Checkpoint at {path} has no 'state_dict' key. "
            "Expected a checkpoint saved with model.state_dict()."
        )
    state = checkpoint["state_dict"]
    model.meanflow = MEANFLOW_INTERVAL_KEY in state
    if model.meanflow:
        dit = model.cfm_decoder.model.diff_estimator
        dim = dit.diff_step_embedding.dim
        dit.interval = nn.Linear(dim, dim, bias=False)
    model.load_state_dict(state, strict=True)
    print(
        "Loaded MeanFlow checkpoint (4-8 steps, cfg=0)."
        if model.meanflow else
        "Loaded original CFM checkpoint (32 steps, cfg=3)."
    )
    return model


class CFMDecoder(nn.Module):
    def __init__(self, config):
        super(CFMDecoder, self).__init__()
        self.model = FlowMatchingTransformer(cfg=config, **config)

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
            cfg=cfg
        )
        return generated