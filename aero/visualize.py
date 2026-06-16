# 타입 힌트를 런타임에 즉시 평가하지 않도록 합니다.
from __future__ import annotations

# 이미지 저장 경로를 다루기 위해 Path를 사용합니다.
from pathlib import Path

# Colab/서버 환경에서 display 없이 PNG를 저장하기 위해 backend를 설정합니다.
import matplotlib

# 화면 출력이 없는 환경에서도 matplotlib이 동작하도록 Agg backend를 사용합니다.
matplotlib.use("Agg")

# 실제 plotting API입니다.
import matplotlib.pyplot as plt
# STFT magnitude 계산에 NumPy를 사용합니다.
import numpy as np


def spectrogram_db(wav: np.ndarray, n_fft: int = 1024, hop_length: int = 256) -> np.ndarray:
    # FFT frame에 곱할 Hann window를 만듭니다.
    window = np.hanning(n_fft).astype(np.float32)
    # waveform이 n_fft보다 짧으면 최소 한 frame을 만들 수 있게 padding합니다.
    if wav.shape[0] < n_fft:
        # 뒤쪽에 0을 붙여 n_fft 길이를 확보합니다.
        wav = np.pad(wav, (0, n_fft - wav.shape[0]))

    # 각 frame의 FFT 결과를 담을 list입니다.
    frames = []
    # hop_length 간격으로 waveform을 잘라 frame을 만듭니다.
    for start in range(0, wav.shape[0] - n_fft + 1, hop_length):
        # 현재 frame에 window를 곱합니다.
        frame = wav[start : start + n_fft] * window
        # real-valued waveform용 FFT를 계산해 저장합니다.
        frames.append(np.fft.rfft(frame))

    # 길이가 아주 짧아 loop에서 frame이 안 생긴 경우를 방어합니다.
    if not frames:
        # 첫 n_fft 구간으로 최소 한 frame을 만듭니다.
        frames = [np.fft.rfft(wav[:n_fft] * window)]

    # complex FFT 결과의 magnitude를 계산합니다.
    mag = np.abs(np.stack(frames, axis=1))
    # magnitude를 dB scale로 바꿉니다.
    db = 20.0 * np.log10(np.maximum(mag, 1e-6))
    # 이미지 contrast를 위해 dB 범위를 제한합니다.
    return np.clip(db, -80.0, 20.0)


def save_spectrogram_image(
    wav: np.ndarray,
    sample_rate: int,
    output_path: str | Path,
    title: str,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> None:
    # waveform에서 dB spectrogram을 계산합니다.
    spec = spectrogram_db(wav, n_fft=n_fft, hop_length=hop_length)
    # x축은 초, y축은 Hz가 되도록 이미지 좌표 범위를 정합니다.
    extent = [0, wav.shape[0] / sample_rate, 0, sample_rate / 2]

    # 하나의 spectrogram 이미지를 그릴 figure와 axis를 만듭니다.
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    # dB spectrogram을 이미지로 표시합니다.
    ax.imshow(spec, origin="lower", aspect="auto", extent=extent, cmap="magma", vmin=-80, vmax=20)
    # 제목에는 LR/HR/PR 구분과 sample rate를 표시합니다.
    ax.set_title(f"{title} ({sample_rate / 1000:g} kHz)")
    # x축 단위는 시간입니다.
    ax.set_xlabel("Time (s)")
    # y축 단위는 주파수입니다.
    ax.set_ylabel("Frequency (Hz)")

    # 출력 경로를 Path 객체로 통일합니다.
    output_path = Path(output_path)
    # PNG를 저장할 폴더가 없으면 생성합니다.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # figure를 PNG 파일로 저장합니다.
    fig.savefig(output_path, dpi=160)
    # 메모리 누수를 막기 위해 figure를 닫습니다.
    plt.close(fig)
