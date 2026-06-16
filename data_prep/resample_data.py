# command line argument를 읽기 위해 사용합니다.
import argparse
# 폴더 생성과 경로 결합에 사용합니다.
import os
# speaker 폴더 단위 병렬 처리를 위해 Pool을 사용합니다.
from multiprocessing import Pool

# wav resampling을 수행하기 위해 sox wrapper를 사용합니다.
import sox


def resample_subdir(data_dir, data_subdir, out_dir, target_sr):
    # 현재 resampling 중인 speaker 폴더 이름을 출력합니다.
    print(f"resampling {data_subdir}")
    # sox 변환기 객체를 생성합니다.
    tfm = sox.Transformer()
    # 출력 wav sample rate를 target_sr로 설정합니다.
    tfm.set_output_format(rate=target_sr)
    # speaker별 출력 폴더 경로입니다.
    out_sub_dir = os.path.join(out_dir, data_subdir)
    # speaker 출력 폴더가 없으면 생성합니다.
    if not os.path.isdir(out_sub_dir):
        # 필요한 speaker 출력 폴더를 만듭니다.
        os.makedirs(out_sub_dir)
    # 입력 speaker 폴더 안의 파일을 하나씩 처리합니다.
    for file in os.listdir(os.path.join(data_dir, data_subdir)):
        # 출력 wav 경로입니다.
        out_path = os.path.join(out_sub_dir, file)
        # 입력 wav 경로입니다.
        in_path = os.path.join(data_dir, data_subdir, file)
        # 이미 출력 파일이 있으면 중복 작업을 건너뜁니다.
        if os.path.isfile(out_path):
            # 이미 존재하는 파일임을 출력합니다.
            print(f"{out_path} already exists.")
        # wav가 아닌 파일은 처리하지 않습니다.
        elif not file.lower().endswith(".wav"):
            # 잘못된 파일 형식을 출력합니다.
            print(f"{in_path}: invalid file type.")
        # wav 파일이면 resampling을 수행합니다.
        else:
            # sox로 입력 파일을 target sample rate 출력 파일로 변환합니다.
            success = tfm.build_file(input_filepath=in_path, output_filepath=out_path)
            # 변환 성공 시 저장 메시지를 출력합니다.
            if success:
                # 저장 성공 메시지입니다.
                print(f"Successfully saved {in_path} to {out_path}")


def resample_data(data_dir, out_dir, target_sr):
    # speaker 폴더 단위로 병렬 resampling을 수행합니다.
    with Pool() as p:
        # 각 speaker 폴더에 대해 resample_subdir 인자를 구성해 병렬 실행합니다.
        p.starmap(
            # worker가 실행할 함수입니다.
            resample_subdir,
            # speaker 폴더별 인자 목록입니다.
            [(data_dir, data_subdir, out_dir, target_sr) for data_subdir in os.listdir(data_dir)],
        )


def parse_args():
    # resampling script의 command line option을 정의합니다.
    parser = argparse.ArgumentParser(description="Resample data.")
    # 원본 speaker 폴더들이 들어 있는 root 폴더입니다.
    parser.add_argument("--data_dir", default="./wav48_silence_trimmed/", help="directory containing source files")
    # resampling 결과를 저장할 root 폴더입니다.
    parser.add_argument("--out_dir", default="./data_prep/VCTK48/24k", help="directory to write target files")
    # 목표 sample rate입니다. 예: 4000, 16000
    parser.add_argument("--target_sr", type=int, default=24000, help="target sample rate")
    # parsing된 argument namespace를 반환합니다.
    return parser.parse_args()


def main():
    # command line argument를 읽습니다.
    args = parse_args()
    # 실행 설정을 출력합니다.
    print(args)

    # 전체 dataset resampling을 수행합니다.
    resample_data(args.data_dir, args.out_dir, args.target_sr)
    # 완료 메시지를 출력합니다.
    print(f"Done resampling to target rate {args.target_sr}.")


# 이 파일을 직접 실행할 때만 main()을 호출합니다.
if __name__ == "__main__":
    # resampling entrypoint입니다.
    main()
