"""Select precision from the loaded checkpoint, never its filename or job hints."""

from torch import nn


PROJECTIONS = {
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}


def projections(layers):
    """Only the repeated attention and MLP projections are eligible."""
    for index, block in enumerate(layers):
        for group, names in PROJECTIONS.items():
            module = getattr(block, group)
            for name in names:
                if type(getattr(module, name)) is nn.Linear:
                    yield f"{index}.{group}.{name}", module, name


def prepare_half(model):
    # Convert only the heavy paths. Never downcast and then restore FP32
    # weights, especially RoPE, adaptive normalization and the interval MLP.
    decoder = model.cfm_decoder.model
    dit = decoder.diff_estimator
    for part in (decoder.cond_emb, dit.cond_mlp, dit.mel_mlp, dit.mel_out_mlp,
                 model.vocoder.model.backbone):
        part.half()
    for _, module, name in projections(dit.layers):
        getattr(module, name).half()


def configure_precision(model, device, use_fp16):
    # CFM's longer integration and CFG amplify small errors. Always leave
    # legacy checkpoints in FP32, even if a caller requested half precision.
    model.use_fp16 = bool(model.meanflow and use_fp16 and str(device).split(":")[0] == "cuda")
    if model.use_fp16:
        prepare_half(model)
