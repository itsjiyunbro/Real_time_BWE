from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
import soundfile as sf
import torchaudio
from torch.utils.data import Dataset

from .stft import spectral_upsampling_configs, wav_to_channels


def _pair_key(path: str) -> str:
    parts = path.replace("\\", "/").split("/")
    return "/".join(parts[-2:])


def _load_meta(path: Path) -> list[tuple[str, int]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing metadata file: {path}\n"
            "Create metadata first, for example:\n"
            "python data_prep/create_meta_files.py --data_dir data_prep/VCTK48/4k "
            "--target_dir egs/vctk/4-16 --json_filename lr\n"
            "python data_prep/create_meta_files.py --data_dir data_prep/VCTK48/16k "
            "--target_dir egs/vctk/4-16 --json_filename hr"
        )
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class BWEDataset(Dataset):
    """Loads paired LR/HR wav files and builds AERO spectral-upsampling examples."""

    def __init__(
        self,
        egs_dir: str,
        split: str,
        lr_json: str,
        hr_json: str,
        lr_sample_rate: int,
        hr_sample_rate: int,
        segment_seconds: float,
        audio_config: dict,
    ) -> None:
        split_dir = Path(egs_dir) / split
        lr_meta = _load_meta(split_dir / lr_json)
        hr_meta = _load_meta(split_dir / hr_json)

        lr_by_key = {_pair_key(path): path for path, _ in lr_meta}
        hr_by_key = {_pair_key(path): path for path, _ in hr_meta}
        keys = sorted(set(lr_by_key) & set(hr_by_key))
        if not keys:
            raise ValueError(f"No matching lr/hr pairs found in {split_dir}")
        if len(keys) != len(lr_by_key) or len(keys) != len(hr_by_key):
            missing_lr = sorted(set(hr_by_key) - set(lr_by_key))[:5]
            missing_hr = sorted(set(lr_by_key) - set(hr_by_key))[:5]
            raise ValueError(
                "lr/hr metadata keys do not match. "
                f"missing lr examples={missing_lr}, missing hr examples={missing_hr}"
            )

        if hr_sample_rate % lr_sample_rate != 0:
            raise ValueError(
                f"Expected integer upsampling scale, got lr={lr_sample_rate}, hr={hr_sample_rate}"
            )

        self.items = [(key, lr_by_key[key], hr_by_key[key]) for key in keys]
        self.split = split
        self.lr_sample_rate = lr_sample_rate
        self.hr_sample_rate = hr_sample_rate
        self.scale = hr_sample_rate // lr_sample_rate
        self.lr_segment_samples = int(round(segment_seconds * lr_sample_rate))
        self.hr_segment_samples = int(round(segment_seconds * hr_sample_rate))
        self.lr_audio_config, self.hr_audio_config = spectral_upsampling_configs(
            audio_config,
            lr_sample_rate=lr_sample_rate,
            hr_sample_rate=hr_sample_rate,
        )

    def __len__(self) -> int:
        return len(self.items)

    def _load_wav(self, path: str, target_sr: int) -> torch.Tensor:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(data).mean(dim=1)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)
        return wav

    def _crop_or_pad(self, lr_wav: torch.Tensor, hr_wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if lr_wav.numel() >= self.lr_segment_samples and hr_wav.numel() >= self.hr_segment_samples:
            max_lr_start = lr_wav.numel() - self.lr_segment_samples
            max_hr_start_as_lr = (hr_wav.numel() - self.hr_segment_samples) // self.scale
            max_start = min(max_lr_start, max_hr_start_as_lr)
            lr_start = torch.randint(0, max_start + 1, ()).item() if self.split == "tr" else 0
            hr_start = lr_start * self.scale
        else:
            lr_start = 0
            hr_start = 0

        lr_segment = lr_wav[lr_start : lr_start + self.lr_segment_samples]
        hr_segment = hr_wav[hr_start : hr_start + self.hr_segment_samples]

        if lr_segment.numel() < self.lr_segment_samples:
            lr_segment = F.pad(lr_segment, (0, self.lr_segment_samples - lr_segment.numel()))
        if hr_segment.numel() < self.hr_segment_samples:
            hr_segment = F.pad(hr_segment, (0, self.hr_segment_samples - hr_segment.numel()))
        return lr_segment, hr_segment

    def __getitem__(self, index: int) -> dict:
        key, lr_path, hr_path = self.items[index]
        lr_wav = self._load_wav(lr_path, self.lr_sample_rate)
        hr_wav = self._load_wav(hr_path, self.hr_sample_rate)

        lr_wav, hr_wav = self._crop_or_pad(lr_wav, hr_wav)
        lr_spec = wav_to_channels(lr_wav, **self.lr_audio_config)
        hr_spec = wav_to_channels(hr_wav, **self.hr_audio_config)

        return {
            "key": key,
            "lr_wav": lr_wav,
            "hr_wav": hr_wav,
            "lr_spec": lr_spec,
            "hr_spec": hr_spec,
        }
