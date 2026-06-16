# 타입 힌트가 런타임에 즉시 평가되지 않도록 합니다.
from __future__ import annotations

# command line argument를 읽기 위해 사용합니다.
import argparse
# 출력 이미지 경로를 다루기 위해 Path를 사용합니다.
from pathlib import Path

# 여러 spectrogram을 한 장에 그리기 위해 pyplot을 사용합니다.
import matplotlib.pyplot as plt
# 타입 힌트와 waveform array 처리를 위해 NumPy를 사용합니다.
import numpy as np
# wav 파일을 읽기 위해 soundfile을 사용합니다.
import soundfile as sf

# dB spectrogram 계산은 aero.visualize의 공통 함수를 사용합니다.
from aero.visualize import spectrogram_db


def parse_args() -> argparse.Namespace:
    # plot_spectrogram.py가 받을 command line option을 정의합니다.
    parser = argparse.ArgumentParser(description="Save spectrogram comparison image.")
    # low-resolution wav 경로입니다.
    parser.add_argument("--lr", required=True, help="Low-resolution input wav.")
    # predicted high-resolution wav 경로입니다.
    parser.add_argument("--pred", required=True, help="Enhanced output wav.")
    # optional high-resolution reference wav 경로입니다.
    parser.add_argument("--hr", help="Optional high-resolution reference wav.")
    # output PNG 경로입니다.
    parser.add_argument("--output", required=True, help="Output image path, e.g. samples/spec.png.")
    # spectrogram 계산용 FFT 크기입니다.
    parser.add_argument("--n-fft", type=int, default=1024)
    # spectrogram frame 간 이동 간격입니다.
    parser.add_argument("--hop-length", type=int, default=256)
    # parsing된 argument namespace를 반환합니다.
    return parser.parse_args()


def load_mono(path: str) -> tuple[np.ndarray, int]:
    # soundfile은 [time, channels] 형태로 wav를 읽습니다.
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    # channel 평균을 내 mono waveform과 sample rate를 반환합니다.
    return wav.mean(axis=1), sr


def plot_one(ax: plt.Axes, wav_path: str, title: str, n_fft: int, hop_length: int) -> None:
    # wav 파일을 mono waveform으로 읽습니다.
    wav, sr = load_mono(wav_path)
    # waveform을 dB spectrogram으로 변환합니다.
    spec = spectrogram_db(wav, n_fft=n_fft, hop_length=hop_length)
    # x축은 초, y축은 Hz가 되도록 image extent를 설정합니다.
    extent = [0, wav.shape[0] / sr, 0, sr / 2]
    # spectrogram을 하나의 subplot에 그립니다.
    ax.imshow(spec, origin="lower", aspect="auto", extent=extent, cmap="magma", vmin=-80, vmax=20)
    # subplot 제목에 이름과 sample rate를 표시합니다.
    ax.set_title(f"{title} ({sr / 1000:g} kHz)")
    # x축 이름입니다.
    ax.set_xlabel("Time (s)")
    # y축 이름입니다.
    ax.set_ylabel("Frequency (Hz)")


def main() -> None:
    # command line argument를 읽습니다.
    args = parse_args()
    # 기본 비교 대상은 LR input과 predicted output입니다.
    paths = [("LR input", args.lr), ("Enhanced", args.pred)]
    # HR reference가 주어지면 세 번째 subplot으로 추가합니다.
    if args.hr:
        # HR reference 비교 항목을 뒤에 추가합니다.
        paths.append(("HR reference", args.hr))

    # 비교 대상 수에 맞춰 가로로 subplot을 만듭니다.
    fig, axes = plt.subplots(1, len(paths), figsize=(5 * len(paths), 4), constrained_layout=True)
    # matplotlib은 subplot이 하나면 list가 아니라 Axes 하나를 반환하므로 통일합니다.
    if len(paths) == 1:
        # 이후 zip 처리 편의를 위해 list로 감쌉니다.
        axes = [axes]

    # 각 wav 파일을 대응되는 subplot에 그립니다.
    for ax, (title, path) in zip(axes, paths):
        # 하나의 wav에 대한 spectrogram subplot을 그립니다.
        plot_one(ax, path, title, args.n_fft, args.hop_length)

    # output 경로를 Path 객체로 통일합니다.
    output = Path(args.output)
    # output 폴더가 없으면 생성합니다.
    output.parent.mkdir(parents=True, exist_ok=True)
    # figure를 PNG 파일로 저장합니다.
    fig.savefig(output, dpi=160)
    # figure를 닫아 메모리를 정리합니다.
    plt.close(fig)
    # 저장 경로를 출력합니다.
    print(f"Saved spectrogram image: {output}")


# 이 파일을 직접 실행할 때만 main()을 호출합니다.
if __name__ == "__main__":
    # spectrogram comparison image 생성 entrypoint입니다.
    main()
