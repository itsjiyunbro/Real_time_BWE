# command line argument를 읽기 위해 사용합니다.
import argparse
# speaker 폴더 안의 wav 파일 목록을 찾기 위해 사용합니다.
import glob
# metadata JSON을 저장하기 위해 사용합니다.
import json
# 폴더 생성과 경로 결합에 사용합니다.
import os
# wav header를 읽는 fallback으로 사용합니다.
import wave
# 간단한 audio info tuple을 만들기 위해 사용합니다.
from collections import namedtuple

# torchaudio.info가 있는 환경에서는 빠르게 wav metadata를 읽기 위해 사용합니다.
import torchaudio

# metadata에 포함할 파일 pattern입니다. 현재 프로젝트는 mic1만 사용합니다.
FILE_PATTERN = "*_mic1.wav"
# 현재 mini dataset의 전체 speaker 수입니다.
TOTAL_N_SPEAKERS = 22
# train speaker 수입니다.
TRAIN_N_SPEAKERS = 20
# validation/test speaker 수입니다.
TEST_N_SPEAKERS = 2

# wav 길이, sample rate, channel 수를 담는 작은 구조체입니다.
Info = namedtuple("Info", ["length", "sample_rate", "channels"])


def get_info(path):
    # 설치된 torchaudio에 info API가 있으면 먼저 사용합니다.
    if hasattr(torchaudio, "info"):
        # wav 파일 metadata를 읽습니다.
        info = torchaudio.info(path)
        # 최신 torchaudio는 num_frames/sample_rate/num_channels 속성을 제공합니다.
        if hasattr(info, "num_frames"):
            # 최신 torchaudio 형식의 metadata를 Info로 변환합니다.
            return Info(info.num_frames, info.sample_rate, info.num_channels)
        # 구버전 torchaudio 형식을 처리합니다.
        siginfo = info[0]
        # 구버전 metadata를 Info로 변환합니다.
        return Info(siginfo.length // siginfo.channels, siginfo.rate, siginfo.channels)

    # torchaudio.info가 없는 환경에서는 Python 표준 wave 모듈을 사용합니다.
    with wave.open(path, "rb") as wav_file:
        # wav header에서 frame 수, sample rate, channel 수를 읽습니다.
        return Info(wav_file.getnframes(), wav_file.getframerate(), wav_file.getnchannels())


def create_subdirs_meta(subdirs_paths, n_samples_limit):
    # 모든 speaker 폴더에서 모은 metadata를 담을 list입니다.
    meta = []

    # speaker 폴더를 하나씩 처리합니다.
    for subdir_path in subdirs_paths:
        # 현재 처리 중인 speaker 폴더를 출력합니다.
        print(f"creating meta for {subdir_path}")
        # speaker 폴더 안에서 mic1 wav 파일만 찾습니다.
        audio_files = glob.glob(os.path.join(subdir_path, FILE_PATTERN))

        # 찾은 wav 파일을 하나씩 metadata로 변환합니다.
        for file in audio_files:
            # sample 수 제한이 있으면 제한에 도달했을 때 중단합니다.
            if n_samples_limit and len(meta) >= n_samples_limit:
                # 현재 speaker loop를 종료합니다.
                break

            # 파일 하나가 깨져도 나머지 파일 metadata 생성은 계속합니다.
            try:
                # wav frame 수와 sample rate 정보를 읽습니다.
                info = get_info(file)
                # metadata에는 파일 경로와 waveform length만 저장합니다.
                meta.append((file, info.length))
            # 읽기 실패 파일은 에러만 출력하고 건너뜁니다.
            except Exception as e:
                # 어떤 파일이 왜 실패했는지 출력합니다.
                print(f"Error reading {file}: {e}")

    # 항상 같은 순서의 JSON이 나오도록 정렬합니다.
    meta.sort()

    # sample 수 제한이 있으면 최종 list를 한 번 더 잘라냅니다.
    if n_samples_limit:
        # train/val 각각 최대 n_samples_limit개만 유지합니다.
        meta = meta[:n_samples_limit]

    # 생성된 metadata list를 반환합니다.
    return meta


def create_meta(data_dir, n_samples_limit=None):
    # data_dir 바로 아래 speaker 폴더 목록을 가져옵니다.
    root, subdirs, _ = next(os.walk(data_dir, topdown=True))
    # speaker 순서를 고정하기 위해 정렬합니다.
    subdirs.sort()
    # 기대한 mini dataset speaker 수와 실제 speaker 수가 같은지 확인합니다.
    assert len(subdirs) == TOTAL_N_SPEAKERS
    # validation/test로 사용할 speaker입니다.
    target_test_speakers = ["p299", "p363"]

    # test speaker 목록입니다.
    test_subdirs = [d for d in subdirs if d in target_test_speakers]
    # train speaker 목록입니다.
    train_subdirs = [d for d in subdirs if d not in target_test_speakers]

    # test speaker 수가 계획과 같은지 확인합니다.
    assert len(test_subdirs) == TEST_N_SPEAKERS
    # train speaker 수가 계획과 같은지 확인합니다.
    assert len(train_subdirs) == TRAIN_N_SPEAKERS

    # train speaker 폴더의 전체 경로를 만듭니다.
    train_subdirs_paths = [os.path.join(root, d) for d in train_subdirs]
    # test speaker 폴더의 전체 경로를 만듭니다.
    test_subdirs_paths = [os.path.join(root, d) for d in test_subdirs]

    # train speaker들에 대한 metadata를 생성합니다.
    train_meta = create_subdirs_meta(train_subdirs_paths, n_samples_limit)
    # validation/test speaker들에 대한 metadata를 생성합니다.
    test_meta = create_subdirs_meta(test_subdirs_paths, n_samples_limit)

    # sample 수 제한이 있으면 train/test 모두 정확히 그 개수인지 확인합니다.
    if n_samples_limit:
        # train metadata 개수를 확인합니다.
        assert len(train_meta) == n_samples_limit
        # validation/test metadata 개수를 확인합니다.
        assert len(test_meta) == n_samples_limit

    # train과 validation/test metadata를 반환합니다.
    return train_meta, test_meta


def parse_args():
    # metadata 생성 script의 command line option을 정의합니다.
    parser = argparse.ArgumentParser(description="Create train/val metadata JSON files.")
    # metadata를 만들 wav root 폴더입니다.
    parser.add_argument("--data_dir", default="data_prep/VCTK48/16k", help="directory containing source files")
    # JSON을 저장할 target root 폴더입니다.
    parser.add_argument("--target_dir", default="egs/vctk/4-16", help="output directory for created json files")
    # 생성할 JSON 파일의 base name입니다. 예: lr 또는 hr
    parser.add_argument("--json_filename", default="hr", help="filename for created json files")
    # 빠른 테스트를 위해 speaker별 전체가 아니라 일부 sample만 쓸 수 있게 합니다.
    parser.add_argument("--n_samples_limit", type=int, help="limit number of files")
    # parsing된 argument namespace를 반환합니다.
    return parser.parse_args()


def main():
    # command line argument를 읽습니다.
    args = parse_args()
    # 실행 설정을 출력합니다.
    print(args)

    # target root 폴더를 생성합니다.
    os.makedirs(args.target_dir, exist_ok=True)
    # train JSON이 들어갈 tr 폴더를 생성합니다.
    os.makedirs(os.path.join(args.target_dir, "tr"), exist_ok=True)
    # validation JSON이 들어갈 val 폴더를 생성합니다.
    os.makedirs(os.path.join(args.target_dir, "val"), exist_ok=True)

    # train/validation metadata를 생성합니다.
    train_meta, test_meta = create_meta(args.data_dir, args.n_samples_limit)

    # train metadata를 pretty JSON 문자열로 변환합니다.
    train_json_object = json.dumps(train_meta, indent=4)
    # validation metadata를 pretty JSON 문자열로 변환합니다.
    test_json_object = json.dumps(test_meta, indent=4)
    # train metadata JSON을 저장합니다.
    with open(os.path.join(args.target_dir, "tr", args.json_filename + ".json"), "w", encoding="utf-8") as train_out:
        # train JSON 내용을 파일에 씁니다.
        train_out.write(train_json_object)
    # validation metadata JSON을 저장합니다.
    with open(os.path.join(args.target_dir, "val", args.json_filename + ".json"), "w", encoding="utf-8") as test_out:
        # validation JSON 내용을 파일에 씁니다.
        test_out.write(test_json_object)

    # 완료 메시지를 출력합니다.
    print(f"Done creating meta for {args.data_dir}.")


# 이 파일을 직접 실행할 때만 main()을 호출합니다.
if __name__ == "__main__":
    # metadata 생성 entrypoint입니다.
    main()
