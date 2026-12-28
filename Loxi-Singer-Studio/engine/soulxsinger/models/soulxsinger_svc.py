import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from typing import Dict
from contextlib import nullcontext
from accelerate import init_empty_weights

from .vocal_segments import build_vocal_segments, inference_windows
from soulxsinger.models.modules.vocoder import Vocoder
from soulxsinger.models.modules.decoder import CFMDecoder, decode_mel
from soulxsinger.models.modules.mel_transform import MelSpectrogramEncoder
from soulxsinger.models.modules.whisper_encoder import WhisperEncoder


def _autocast_if(enabled: bool):
    """Return autocast(context) if enabled else no-op context. Use: with _autocast_if(use_amp): ..."""
    return torch.amp.autocast(device_type="cuda", enabled=True) if enabled else nullcontext()

class SoulXSingerSVC(nn.Module):
    """
    SoulXSinger SVC model.
    """
    def __init__(self, config: Dict, *, empty_weights=False):
        super(SoulXSingerSVC, self).__init__()
        self.audio_cfg = config.audio
        enc_cfg = config.model.encoder
        cfm_cfg = config.model.flow_matching
        
        self.whisper_encoder = WhisperEncoder()
        self.f0_encoder = nn.Embedding(enc_cfg["f0_bin"], enc_cfg["f0_dim"])
        # The checkpoint supplies the parameters, but not RoPE frequencies.
        with init_empty_weights(include_buffers=False) if empty_weights else nullcontext():
            self.cfm_decoder = CFMDecoder(cfm_cfg)
            self.mel = MelSpectrogramEncoder(self.audio_cfg)
            self.vocoder = Vocoder()

    @staticmethod
    def f0_to_coarse(f0, f0_bin=361, f0_min=32.7031956625, f0_shift=0):
        """
        Convert continuous F0 values to discrete F0 bins (SIL and C1 - B6, 361 bins).
        args:
            f0: continuous F0 values
            f0_bin: number of F0 bins
            f0_min: minimum F0 value
            f0_shift: shift value for F0 bins
        returns:
            f0_coarse: discrete F0 bins
        """
        is_torch = isinstance(f0, torch.Tensor)
        uv_mask = f0 <= 0    

        if is_torch:  
            f0_safe = f0.float().clamp_min(f0_min)
            f0_cents = 1200 * torch.log2(f0_safe / f0_min)
        else:
            f0_safe = np.maximum(f0, f0_min)
            f0_cents = 1200 * np.log2(f0_safe / f0_min)

        f0_coarse = (f0_cents / 20) + 1
        
        if is_torch:
            f0_coarse = torch.round(f0_coarse).long()
            f0_coarse = torch.clamp(f0_coarse, min=1, max=f0_bin - 1)
        else:
            f0_coarse = np.rint(f0_coarse).astype(int)
            f0_coarse = np.clip(f0_coarse, 1, f0_bin - 1)

        f0_coarse[uv_mask] = 0

        if f0_shift != 0:
            if is_torch:
                voiced = f0_coarse > 0
                if voiced.any():
                    shifted = f0_coarse[voiced] + f0_shift
                    f0_coarse[voiced] = torch.clamp(shifted, 1, f0_bin - 1)
            else:
                voiced = f0_coarse > 0
                if np.any(voiced):
                    shifted = f0_coarse[voiced] + f0_shift
                    f0_coarse[voiced] = np.clip(shifted, 1, f0_bin - 1)
        
        return f0_coarse

    build_vocal_segments = staticmethod(build_vocal_segments)

    def infer(
        self, 
        pt_wav: str|torch.Tensor,
        gt_wav: str|torch.Tensor,
        pt_f0: str|torch.Tensor,
        gt_f0: str|torch.Tensor,
        auto_shift=False,
        pitch_shift=0,
        n_steps=32,
        cfg=3,
        use_fp16=False,
        mps_fp16=False,
    ):
        """
        SVC inference pipeline. First build vocal segments based on F0 contour, then run inference for each segment and merge results.
        args:
            pt_wav: prompt waveform path or tensor
            gt_wav: target waveform path or tensor
            pt_f0: prompt F0 path or tensor
            gt_f0: target F0 path or tensor
            auto_shift: whether to automatically calculate pitch shift based on median F0 of prompt and target
            pitch_shift: manual pitch shift in semitones (overrides auto_shift if > 0)
            n_steps: number of diffusion steps for inference
            cfg: classifier-free guidance scale for inference
            use_fp16: enable selective FP16 with MeanFlow on CUDA or HIP.
            mps_fp16: opt into MeanFlow diffusion autocast on Apple GPU only.
        """

        # calculate auto pitch shift
        if auto_shift and pitch_shift == 0:
            if gt_f0 is not None and pt_f0 is not None:
                gt_f0_median = torch.median(gt_f0[gt_f0 > 0])
                pt_f0_median = torch.median(pt_f0[pt_f0 > 0])
                pitch_shift = torch.round(torch.log2(pt_f0_median / gt_f0_median) * 1200 / 100).int().item()
            else:
                print("Warning: pitch_shift is True but note_pitch or f0 is None. Set f0_shift to 0.")
                pitch_shift = 0
        else:
            pitch_shift = pitch_shift

        use_fp16 = use_fp16 and pt_wav.is_cuda and self.meanflow
        # Keep the original F0 through logarithmic binning.
        pt_mel = self.mel(pt_wav.float() if pt_wav.dtype != torch.float32 else pt_wav)
        if use_fp16:
            pt_mel = pt_mel.half()

        # The prompt does not change between segments of a long take.
        with _autocast_if(use_fp16):
            prompt = self.whisper_encoder.encode(pt_wav, sr=self.audio_cfg.sample_rate)

        hop = self.audio_cfg.hop_size
        frames = (gt_wav.shape[-1] + hop - 1) // hop
        if gt_f0.shape[-1] < frames:
            mode = "replicate" if gt_f0.shape[-1] else "constant"
            gt_f0 = F.pad(gt_f0, (0, frames - gt_f0.shape[-1]), mode=mode)
        gt_f0 = gt_f0[:, :frames]

        # if target audio is less than 30 seconds, infer the whole audio
        if gt_wav.shape[-1] < 30 * self.audio_cfg.sample_rate:
            with _autocast_if(use_fp16):
                generated_audio = self.infer_segment(
                    pt_mel=pt_mel,
                    pt_content_feat=prompt,
                    gt_wav=gt_wav,
                    pt_f0=pt_f0,
                    gt_f0=gt_f0,
                    pitch_shift=pitch_shift,
                    n_steps=n_steps,
                    cfg=cfg,
                    mps_fp16=mps_fp16,
                )
            return generated_audio.reshape_as(gt_wav), pitch_shift

        f0_rate = self.audio_cfg.sample_rate // self.audio_cfg.hop_size
        overlap_segments, segments = inference_windows(
            gt_f0, f0_rate, gt_wav.shape[-1] / self.audio_cfg.sample_rate
        )

        generated_audio = torch.zeros_like(gt_wav)
        for idx in tqdm(range(len(segments)), total=len(segments), desc="Inferring segments (SVC)", dynamic_ncols=True):
            overlap_start_sec, overlap_end_sec = overlap_segments[idx]
            seg_start_sec, seg_end_sec = segments[idx]

            wav_start = int(round(overlap_start_sec * self.audio_cfg.sample_rate))
            wav_end = int(round(overlap_end_sec * self.audio_cfg.sample_rate))
            f0_start = int(round(overlap_start_sec * f0_rate))
            f0_end = (wav_end + hop - 1) // hop

            wav_start = max(0, min(wav_start, gt_wav.shape[-1]))
            wav_end = max(wav_start, min(wav_end, gt_wav.shape[-1]))
            f0_start = max(0, min(f0_start, gt_f0.shape[-1]))
            f0_end = max(f0_start, min(f0_end, gt_f0.shape[-1]))

            segment_gt_wav = gt_wav[:, wav_start:wav_end]
            segment_gt_f0 = gt_f0[:, f0_start:f0_end]
            with _autocast_if(use_fp16):
                segment_generated_audio = self.infer_segment(
                    pt_mel=pt_mel,
                    pt_content_feat=prompt,
                    gt_wav=segment_gt_wav,
                    pt_f0=pt_f0,
                    gt_f0=segment_gt_f0,
                    pitch_shift=pitch_shift,
                    n_steps=n_steps,
                    cfg=cfg,
                    mps_fp16=mps_fp16,
                )

            segment_start = int(round(seg_start_sec * self.audio_cfg.sample_rate))
            segment_end = int(round(seg_end_sec * self.audio_cfg.sample_rate))
            segment_generated_audio = segment_generated_audio[segment_start - wav_start: segment_end - wav_start]

            generated_audio[:, segment_start:segment_end] = segment_generated_audio
    
        return generated_audio, pitch_shift

    def infer_segment(
        self, pt_mel, pt_content_feat, gt_wav, pt_f0, gt_f0,
        pitch_shift=0, n_steps=32, cfg=3, mps_fp16=False,
    ):
        len_prompt_mel = pt_mel.shape[1]
        pt_f0 = F.pad(pt_f0, (0, max(0, len_prompt_mel - pt_f0.shape[1])))[:, :len_prompt_mel]

        f0_course_pt = self.f0_to_coarse(pt_f0)
        f0_course_gt = self.f0_to_coarse(gt_f0, f0_shift=round(float(pitch_shift) * 5))
        f0_course = torch.cat([f0_course_pt, f0_course_gt], 1)

        gt_content_feat = self.whisper_encoder.encode(gt_wav, sr=self.audio_cfg.sample_rate)
        t_pt, t_gt = f0_course_pt.shape[1], f0_course_gt.shape[1]
        pt_content_feat = F.pad(pt_content_feat, (0, 0, 0, max(0, t_pt - pt_content_feat.shape[1])))[:, :t_pt, :]
        gt_content_feat = F.pad(gt_content_feat, (0, 0, 0, max(0, t_gt - gt_content_feat.shape[1])))[:, :t_gt, :]

        content_feat = torch.cat([pt_content_feat, gt_content_feat], 1)

        f0_feat = self.f0_encoder(f0_course)
        features = content_feat + f0_feat
        
        gt_decoder_inp = features[:, len_prompt_mel:, :]
        pt_decoder_inp = features[:, :len_prompt_mel, :]

        # Both Whisper passes and F0 conditioning stay outside MPS autocast.
        generated_mel = decode_mel(
            self, pt_mel, pt_decoder_inp, gt_decoder_inp, n_steps, cfg, mps_fp16
        )

        generated_audio = self.vocoder(generated_mel.transpose(1, 2)[0:1, ...])
        generated_audio = generated_audio.squeeze().float()

        # cut or pad to match gt_wav length
        if generated_audio.shape[-1] > gt_wav.shape[-1]:
            generated_audio = generated_audio[:gt_wav.shape[-1]]
        elif generated_audio.shape[-1] < gt_wav.shape[-1]:
            generated_audio = F.pad(generated_audio, (0, gt_wav.shape[-1] - generated_audio.shape[-1]))

        return generated_audio