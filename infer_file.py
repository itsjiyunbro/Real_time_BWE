# 타입 힌트가 런타임에 즉시 평가되지 않도록 합니다.
from __future__ import annotations

# command line argument를 읽기 위해 사용합니다.
import argparse
# 파일 경로를 다루기 위해 Path를 사용합니다.
from pathlib import Path

# wav 저장 전 dtype 변환에 사용합니다.
import numpy as np
# wav 파일 읽기/쓰기에 사용합니다.
import soundfile as sf
# tensor 연산과 checkpoint loading에 사용합니다.
import torch
# sample rate 변환에 사용합니다.
import torchaudio

from aero.bypass import apply_input_polarity, compose_low_band_bypass, make_low_band_baseline

# 추론에 사용할 mini-AERO 모델입니다.
from aero.model import build_model
# spectrogram 변환과 waveform 복원 helper입니다.
from aero.stft import channels_to_wav, spectral_upsampling_configs, wav_to_channels
# config/device/folder/archive utility입니다.
from aero.utils import copy_to_versioned_results, ensure_dir, get_device, load_config
# spectrogram PNG 저장 helper입니다.
from aero.visualize import save_spectrogram_image


def parse_args() -> argparse.Namespace:
    # infer_file.py가 받을 command line option을 정의합니다.
    parser = argparse.ArgumentParser(description="Run a trained mini-AERO model on one wav file.")
    # config YAML 경로입니다.
    parser.add_argument("--config", default="configs/main_config.yaml")
    # 학습된 checkpoint 경로입니다.
    parser.add_argument("--checkpoint", required=True)
    # low-resolution 입력 wav 경로입니다.
    parser.add_argument("--input", required=True)
    # sample 출력 폴더입니다. 기존 wav 경로 입력도 호환 처리합니다.
    parser.add_argument(
        "--output",
        default="samples",
        help="Output directory. Legacy wav paths are accepted; files are saved with standard sample names.",
    )
    # optional high-resolution reference 경로입니다.
    parser.add_argument("--hr", help="Optional high-resolution reference wav. If omitted, infers it from configured rates.")
    # parsing된 argument namespace를 반환합니다.
    return parser.parse_args()


def load_mono(path: str) -> tuple[torch.Tensor, int]:
    # soundfile은 [time, channels] 형태로 wav를 읽습니다.
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    # channel 평균을 내서 mono waveform [time]으로 반환합니다.
    return torch.from_numpy(data).mean(dim=1), sr


def crop_or_pad(wav: torch.Tensor, length: int) -> torch.Tensor:
    # waveform이 원하는 길이보다 길면 앞에서부터 자릅니다.
    if wav.numel() > length:
        # 지정한 length까지만 유지합니다.
        return wav[:length]
    # waveform이 원하는 길이보다 짧으면 뒤쪽에 0을 붙입니다.
    if wav.numel() < length:
        # torch padding으로 length 차이만큼 뒤쪽 padding을 추가합니다.
        return torch.nn.functional.pad(wav, (0, length - wav.numel()))
    # 이미 길이가 맞으면 그대로 반환합니다.
    return wav


def output_dir_from_arg(output_arg: str) -> Path:
    # output argument를 Path 객체로 통일합니다.
    output = Path(output_arg)
    # 사용자가 .wav 파일명을 넣어도 parent directory만 output folder로 사용합니다.
    output_dir = output.parent if output.suffix.lower() == ".wav" else output
    # output이 현재 폴더 또는 빈 값이면 samples 폴더를 기본값으로 사용합니다.
    if str(output_dir) in ("", "."):
        # 기본 sample 저장 폴더입니다.
        output_dir = Path("samples")
    # 과거 버전의 outputs 폴더 입력은 새 정책인 samples로 redirect합니다.
    if output_dir.name == "outputs":
        # outputs와 같은 parent 아래 samples 폴더를 사용합니다.
        output_dir = output_dir.with_name("samples")
    # 최종 output directory를 반환합니다.
    return output_dir


def infer_hr_path(input_path: Path, lr_sample_rate: int, hr_sample_rate: int) -> Path | None:
    # 예: 4000 -> "4k" token을 만듭니다.
    lr_token = f"{lr_sample_rate // 1000}k"
    # 예: 16000 -> "16k" token을 만듭니다.
    hr_token = f"{hr_sample_rate // 1000}k"
    # Path.parts로 경로를 폴더 단위로 나눕니다.
    parts = list(input_path.parts)
    # 각 path component를 확인합니다.
    for idx, part in enumerate(parts):
        # 4k 폴더를 찾으면 같은 위치를 16k로 바꿔봅니다.
        if part == lr_token:
            # 예: data_prep/VCTK48/8k/... -> data_prep/VCTK48/16k/... 후보입니다.
            candidate = Path(*parts[:idx], hr_token, *parts[idx + 1 :])
            # 후보 파일이 실제로 있으면 HR reference로 사용합니다.
            if candidate.is_file():
                # 찾은 HR 경로를 반환합니다.
                return candidate
    # 자동 추론에 실패하면 None을 반환합니다.
    return None


def save_wav_and_spec(
    wav: torch.Tensor,
    sample_rate: int,
    wav_path: Path,
    spec_path: Path,
    title: str,
    archive_prediction: bool = False,
) -> None:
    # torch tensor를 CPU numpy float32 array로 바꿉니다.
    wav_np = wav.detach().cpu().numpy().astype(np.float32)
    # wav 파일을 저장합니다.
    sf.write(str(wav_path), wav_np, sample_rate)
    # 같은 waveform의 spectrogram PNG를 저장합니다.
    save_spectrogram_image(wav_np, sample_rate, spec_path, title)
    # wav 저장 경로를 출력합니다.
    print(f"Saved wav: {wav_path}")
    # spectrogram 저장 경로를 출력합니다.
    print(f"Saved spectrogram: {spec_path}")
    # prediction artifact만 versioned results에도 복사합니다.
    if archive_prediction:
        # predicted wav를 results/vX 폴더에 복사합니다.
        archived_wav = copy_to_versioned_results(wav_path)
        # predicted spectrogram을 results/vX 폴더에 복사합니다.
        archived_spec = copy_to_versioned_results(spec_path)
        # archive wav 경로를 출력합니다.
        print(f"Archived prediction wav: {archived_wav}")
        # archive spectrogram 경로를 출력합니다.
        print(f"Archived prediction spectrogram: {archived_spec}")


def main() -> None:
    # command line argument를 읽습니다.
    args = parse_args()
    # YAML config를 dict로 읽습니다.
    config = load_config(args.config)
    # config와 CUDA availability에 따라 device를 선택합니다.
    device = get_device(config["device"])

    # checkpoint를 지정 device에 맞춰 로드합니다.
    checkpoint = torch.load(args.checkpoint, map_location=device)
    # checkpoint 안에 저장된 config가 있으면 우선 사용합니다.
    checkpoint_config = checkpoint.get("config", config)
    # 학습 때 사용한 audio config를 복원합니다.
    config["audio"] = checkpoint_config.get("audio", config["audio"])
    # 학습 때 사용한 model config를 복원합니다.
    config["model"] = checkpoint_config.get("model", config["model"])
    # A checkpoint without bypass metadata is a legacy full-spectrum model.
    config["low_band_bypass"] = checkpoint_config.get("low_band_bypass", {"enabled": False})
    # 학습 때 사용한 low-resolution sample rate를 복원합니다.
    config["data"]["lr_sample_rate"] = checkpoint_config.get("data", config["data"]).get(
        "lr_sample_rate", config["data"]["lr_sample_rate"]
    )
    # 학습 때 사용한 high-resolution sample rate를 복원합니다.
    config["data"]["hr_sample_rate"] = checkpoint_config.get("data", config["data"]).get(
        "hr_sample_rate", config["data"]["hr_sample_rate"]
    )

    # checkpoint config와 같은 구조의 모델을 생성합니다.
    model = build_model(config["model"]).to(device)
    # checkpoint에서 모델 weight를 복원합니다.
    model.load_state_dict(checkpoint["model_state_dict"])
    # 추론에서는 모델을 evaluation mode로 두어 deterministic하게 실행합니다.
    model.eval()

    # 입력 wav 경로를 Path 객체로 만듭니다.
    input_path = Path(args.input)
    # 입력 wav를 mono tensor로 읽습니다.
    wav, sr = load_mono(str(input_path))
    # config에서 low-resolution sample rate를 꺼냅니다.
    lr_sr = config["data"]["lr_sample_rate"]
    # config에서 high-resolution sample rate를 꺼냅니다.
    hr_sr = config["data"]["hr_sample_rate"]
    # 입력 wav sample rate가 lr_sr과 다르면 lr_sr로 맞춥니다.
    if sr != lr_sr:
        # 예: 사용자가 다른 sample rate 파일을 넣어도 4 kHz 기준으로 맞춥니다.
        wav = torchaudio.functional.resample(wav, sr, lr_sr)
    # 모델 입력 spectrogram을 만들기 위해 lr wav를 hr sample rate로 upsample합니다.
    lr_audio_config, hr_audio_config = spectral_upsampling_configs(
        config["audio"],
        lr_sample_rate=lr_sr,
        hr_sample_rate=hr_sr,
    )
    # ISTFT 출력 길이를 고정하기 위해 upsample된 길이를 저장합니다.
    wav = apply_input_polarity(wav, config.get("low_band_bypass"))
    length = int(round(wav.numel() * hr_sr / lr_sr))

    # 추론 중에는 gradient가 필요 없습니다.
    with torch.no_grad():
        # upsample된 LR waveform을 real/imag spectrogram channel로 바꿉니다.
        lr_spec = wav_to_channels(wav.to(device), **lr_audio_config).unsqueeze(0)
        # 모델이 predicted HR spectrogram을 생성합니다.
        baseline_spec = None
        if config.get("low_band_bypass", {}).get("enabled", False):
            baseline_spec = make_low_band_baseline(
                wav.to(device),
                lr_sample_rate=lr_sr,
                hr_sample_rate=hr_sr,
                hr_audio_config=hr_audio_config,
            ).unsqueeze(0)
        network_output = model(lr_spec)
        pred_spec = compose_low_band_bypass(
            network_output,
            baseline_spec,
            audio_config=config["audio"],
            hr_sample_rate=hr_sr,
            bypass_config=config.get("low_band_bypass"),
        )
        # predicted spectrogram을 waveform으로 복원합니다.
        pred_wav = channels_to_wav(pred_spec, length=length, **hr_audio_config).squeeze(0)
        # wav 저장 전 amplitude를 [-1, 1] 범위로 제한하고 CPU로 옮깁니다.
        pred_wav = pred_wav.clamp(-1.0, 1.0).cpu()

    # output argument에서 실제 sample 저장 폴더를 결정하고 생성합니다.
    output_dir = ensure_dir(output_dir_from_arg(args.output))
    # 파일 이름 prefix는 입력 wav stem을 사용합니다.
    sample_id = input_path.stem

    # 사용자가 --hr을 주면 그것을 쓰고, 아니면 설정된 LR 경로에서 HR 경로를 추론합니다.
    hr_path = Path(args.hr) if args.hr else infer_hr_path(input_path, lr_sr, hr_sr)
    # HR reference waveform을 담을 변수입니다.
    hr_wav = None
    # HR reference 파일이 있으면 읽습니다.
    if hr_path and hr_path.is_file():
        # HR wav를 mono tensor로 읽습니다.
        hr_wav, hr_file_sr = load_mono(str(hr_path))
        # HR 파일 sample rate가 config와 다르면 맞춥니다.
        if hr_file_sr != hr_sr:
            # HR reference도 모델 출력과 같은 sample rate로 맞춥니다.
            hr_wav = torchaudio.functional.resample(hr_wav, hr_file_sr, hr_sr)
        # prediction과 길이가 같도록 crop 또는 padding합니다.
        hr_wav = crop_or_pad(hr_wav, length)
    # HR reference를 찾지 못한 경우입니다.
    else:
        # HR 저장만 건너뛰고 LR/PR 저장은 계속합니다.
        print("High-resolution reference not found; skipping *_hr.wav and *_hr_spec.png.")

    # low-resolution 원본 wav와 spectrogram을 저장합니다.
    save_wav_and_spec(
        # 4 kHz low-resolution waveform입니다.
        wav,
        # low-resolution sample rate입니다.
        lr_sr,
        # 요청된 파일명 규칙의 LR wav 경로입니다.
        output_dir / f"{sample_id}_lr.wav",
        # 요청된 파일명 규칙의 LR spectrogram 경로입니다.
        output_dir / f"{sample_id}_lr_spec.png",
        # spectrogram 제목입니다.
        "Low-resolution",
    )
    # HR reference가 있으면 저장합니다.
    if hr_wav is not None:
        # high-resolution reference wav와 spectrogram을 저장합니다.
        save_wav_and_spec(
            # 16 kHz high-resolution reference waveform입니다.
            hr_wav,
            # high-resolution sample rate입니다.
            hr_sr,
            # 요청된 파일명 규칙의 HR wav 경로입니다.
            output_dir / f"{sample_id}_hr.wav",
            # 요청된 파일명 규칙의 HR spectrogram 경로입니다.
            output_dir / f"{sample_id}_hr_spec.png",
            # spectrogram 제목입니다.
            "High-resolution reference",
        )
    # predicted high-resolution wav와 spectrogram을 저장합니다.
    save_wav_and_spec(
        # 모델이 예측한 waveform입니다.
        pred_wav,
        # predicted waveform은 high-resolution sample rate입니다.
        hr_sr,
        # 요청된 파일명 규칙의 PR wav 경로입니다.
        output_dir / f"{sample_id}_pr.wav",
        # 요청된 파일명 규칙의 PR spectrogram 경로입니다.
        output_dir / f"{sample_id}_pr_spec.png",
        # spectrogram 제목입니다.
        "Predicted high-resolution",
        # PR artifact는 versioned results에도 복사합니다.
        archive_prediction=True,
    )


# 이 파일을 직접 실행할 때만 main()을 호출합니다.
if __name__ == "__main__":
    # single-file inference entrypoint입니다.
    main()
