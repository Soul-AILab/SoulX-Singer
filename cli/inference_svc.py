import os
import torch
import json
import argparse
from tqdm import tqdm
import numpy as np
import soundfile as sf
from collections import OrderedDict
from omegaconf import DictConfig

from soulxsinger.utils.file_utils import load_config
from soulxsinger.models.soulxsinger_svc import SoulXSingerSVC
from soulxsinger.models.modules.decoder import load_singer_weights
from soulxsinger.utils.audio_utils import load_wav


def build_model(
    model_path: str,
    config: DictConfig,
    device: str = "cuda",
    use_fp16: bool = False,
):
    """
    Build the model from the pre-trained model path and model configuration.

    Args:
        model_path (str): Path to the checkpoint file.
        config (DictConfig): Model configuration.
        device (str, optional): Device to use. Defaults to "cuda".
        use_fp16 (bool, optional): If True and device is CUDA, convert model to FP16 after load. Defaults to False.

    Returns:
        SoulXSingerSVC: The initialized model.
    """

    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}. "
            "Please download the pretrained model and place it at the path, or set --model_path."
        )
    model = SoulXSingerSVC(config).to(device)
    print("Model initialized.")
    print("Model parameters:", sum(p.numel() for p in model.parameters()) / 1e6, "M")
    
    load_singer_weights(model, model_path)

    if use_fp16 and ((isinstance(device, str) and device.startswith("cuda")) or (hasattr(device, "type") and getattr(device, "type", None) == "cuda")):
        if getattr(model, "meanflow", False):
            # MeanFlow uses selective FP16 through autocast in infer(); keep
            # vocoder, mel, rotary frequencies and normalization in FP32.
            print("MeanFlow: selective FP16 enabled during inference.")
        else:
            model.half()
            model.mel.float()
            print("Model converted to FP16 (mel kept in FP32).")
    print("Model checkpoint loaded.")
    model.eval()
    model.to(device)

    return model


def process(args, config, model: torch.nn.Module):
    """Run the full inference pipeline given a data_processor and model.
    """

    os.makedirs(args.save_dir, exist_ok=True)
    pt_wav = load_wav(args.prompt_wav_path, config.audio.sample_rate).to(args.device)
    gt_wav = load_wav(args.target_wav_path, config.audio.sample_rate).to(args.device)
    pt_f0 = torch.from_numpy(np.load(args.prompt_f0_path)).unsqueeze(0).to(args.device)
    gt_f0 = torch.from_numpy(np.load(args.target_f0_path)).unsqueeze(0).to(args.device)

    n_step = getattr(args, "n_steps", None)
    cfg = getattr(args, "cfg", None)
    if getattr(model, "meanflow", False):
        n_step = 4 if n_step is None else n_step
        cfg = 0.0 if cfg is None else cfg
        if n_step not in (1, 2, 4, 8) or cfg != 0:
            raise ValueError(
                "MeanFlow supports 1, 2, 4 or 8 steps with cfg=0 "
                "(guidance is built into the weights)."
            )
    else:
        n_step = config.infer.n_steps if n_step is None else n_step
        cfg = config.infer.cfg if cfg is None else cfg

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
            use_fp16=args.use_fp16,
        )
    generated_audio = generated_audio.squeeze().float().cpu().numpy()
    if args.pitch_shift != generated_shift:
        args.pitch_shift = generated_shift
        # print(f"Applied pitch shift of {generated_shift} semitones to match GT F0 contour.")

    sf.write(os.path.join(args.save_dir, "generated.wav"), generated_audio, config.audio.sample_rate)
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
    parser.add_argument(
        "--n_steps", type=int, default=None,
        help="Sampling steps (MeanFlow: 1/2/4/8, defaults to 4; CFM: defaults to config.yaml)",
    )
    parser.add_argument(
        "--cfg", type=float, default=None,
        help="CFG scale (MeanFlow must be 0; CFM: defaults to config.yaml)",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=False,
        help="Use FP16 inference (faster on GPU)",
    )
    args = parser.parse_args()
    args.use_fp16 = args.fp16

    config = load_config(args.config)
    main(args, config)
