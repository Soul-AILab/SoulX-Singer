import os
import sys
from pathlib import Path
import torch
import json
import argparse
from tqdm import tqdm
import numpy as np
import soundfile as sf
from collections import OrderedDict
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soulxsinger.utils.file_utils import load_config
from soulxsinger.models.soulxsinger_svc import SoulXSingerSVC
from soulxsinger.utils.audio_utils import load_wav
from soulxsinger.models.weight_only import configure_precision


def build_model(
    model_path: str,
    config: DictConfig,
    device: str = "cuda",
    use_fp16: bool = False,
    *, progress=None,
):
    """
    Build the model from the pre-trained model path and model configuration.

    Args:
        model_path (str): Path to the checkpoint file.
        config (DictConfig): Model configuration.
        device (str, optional): Device to use. Defaults to "cuda".
        use_fp16 (bool, optional): Use selective FP16 for MeanFlow on CUDA or HIP. Defaults to False.

    Returns:
        SoulXSingerSVC: The initialized model.
    """

    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}. "
            "Please download the pretrained model and place it at the path, or set --model_path."
        )
    model = SoulXSingerSVC(config)
    print("Model initialized.")
    print("Model parameters:", sum(p.numel() for p in model.parameters()) / 1e6, "M")
    
    from soulxsinger.models.modules.decoder import load_singer_weights
    if progress:
        progress("weights")
    load_singer_weights(model, model_path)
    configure_precision(model, device, use_fp16)
    model.eval()
    if progress:
        progress("device")
    model.to(device)

    return model


def protect_pcm16(samples):
    """Apply one gain to the merged take, preserving dynamics across segments."""
    peak = float(np.max(np.abs(samples)))
    if not np.isfinite(peak):
        raise ValueError("SVC produced non-finite samples")
    if peak > 32767 / 32768:
        return samples * (0.999 / peak)
    return samples


def process(args, config, model: torch.nn.Module):
    """Run the full inference pipeline given a data_processor and model.
    """

    os.makedirs(args.save_dir, exist_ok=True)
    pt_wav = load_wav(args.prompt_wav_path, config.audio.sample_rate).to(args.device)
    gt_wav = load_wav(args.target_wav_path, config.audio.sample_rate).to(args.device)
    pt_f0 = torch.from_numpy(np.load(args.prompt_f0_path)).unsqueeze(0).to(args.device)
    gt_f0 = torch.from_numpy(np.load(args.target_f0_path)).unsqueeze(0).to(args.device)

    n_step, cfg = getattr(args, "n_steps", None), getattr(args, "cfg", None)
    if n_step is None:
        n_step = 4 if model.meanflow else config.infer.n_steps
    if cfg is None:
        cfg = 0.0 if model.meanflow else config.infer.cfg

    with torch.no_grad():
        generated_audio, generated_shift = model.infer(
            pt_wav=pt_wav,
            gt_wav=gt_wav,
            pt_f0=pt_f0,
            gt_f0=gt_f0,
            auto_shift=args.auto_shift, 
            pitch_shift=args.pitch_shift, 
            n_steps=n_step, 
            cfg=cfg,
            use_fp16=model.use_fp16,
            mps_fp16=getattr(args, "mps_fp16", False),
        )
    generated_audio = generated_audio.squeeze().float().cpu().numpy()
    if args.pitch_shift != generated_shift:
        args.pitch_shift = generated_shift
        # print(f"Applied pitch shift of {generated_shift} semitones to match GT F0 contour.")

    try:
        samples = protect_pcm16(generated_audio)
    except ValueError as exc:
        if getattr(args, "mps_fp16", False):
            raise RuntimeError("MPS FP16 returned invalid SVC audio") from exc
        raise
    sf.write(os.path.join(args.save_dir, "generated.wav"), samples, config.audio.sample_rate)
    print(f"Generated audio saved to {os.path.join(args.save_dir, 'generated.wav')}")


def main(args, config):
    model = build_model(
        model_path=args.model_path,
        config=config,
        device=args.device,
        use_fp16=getattr(args, "use_fp16", False),
    )
    process(args, config, model)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model_path", type=str, default='pretrained_models/soulx-singer/model.pt')
    parser.add_argument("--config", type=str, default='soulxsinger/config/soulxsinger.yaml')
    parser.add_argument("--prompt_wav_path", type=str, default='example/audio/zh_prompt.wav')
    parser.add_argument("--target_wav_path", type=str, default='example/audio/zh_target.wav')
    parser.add_argument("--prompt_f0_path", type=str, default='example/audio/zh_prompt_f0.npy')
    parser.add_argument("--target_f0_path", type=str, default='example/audio/zh_target_f0.npy')
    parser.add_argument("--save_dir", type=str, default='outputs')
    parser.add_argument("--auto_shift", action="store_true")
    parser.add_argument("--pitch_shift", type=int, default=0)
    parser.add_argument("--n_steps", type=int)
    parser.add_argument("--cfg", type=float)
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=False,
        help="Use selective FP16 for MeanFlow on CUDA or HIP",
    )
    args = parser.parse_args()
    args.use_fp16 = args.fp16

    config = load_config(args.config)
    main(args, config)
