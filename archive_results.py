# 타입 힌트가 런타임에 즉시 평가되지 않도록 합니다.
from __future__ import annotations

# command line argument를 읽기 위해 사용합니다.
import argparse
# archive summary JSON을 저장하기 위해 사용합니다.
import json
# checkpoint/sample/config 파일 복사에 사용합니다.
import shutil
# archive 생성 시각과 파일 수정 시각을 기록하기 위해 사용합니다.
from datetime import datetime
# 경로 처리를 OS 독립적으로 하기 위해 Path를 사용합니다.
from pathlib import Path
# metadata dict 타입 힌트를 위해 Any를 사용합니다.
from typing import Any

# 현재 framework version을 archive 이름과 metadata에 사용합니다.
from aero import __version__
from aero.utils import remove_tree


def current_time() -> str:
    # 현재 local timezone 기준 시각을 ISO 문자열로 반환합니다.
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_args() -> argparse.Namespace:
    # archive_results.py가 받을 command line option을 정의합니다.
    parser = argparse.ArgumentParser(description="Archive checkpoints and sample outputs for version comparison.")
    # results 아래에 만들 archive 폴더 이름입니다.
    parser.add_argument("--name", default=f"v{__version__}_archive", help="Archive folder name under --output-root.")
    # archive root 폴더입니다.
    parser.add_argument("--output-root", default="results", help="Root directory for archived results.")
    # 복사할 checkpoint 폴더입니다.
    parser.add_argument("--checkpoint-dir", default="checkpoints_causal", help="Checkpoint directory to copy.")
    # 복사할 sample output 폴더입니다.
    parser.add_argument("--samples-dir", default="samples", help="Sample output directory to copy.")
    # 복사할 config 파일입니다.
    parser.add_argument("--config", default="configs/main_config.yaml", help="Training config to copy.")
    parser.add_argument(
        "--versioned-results-dir",
        default=f"results/v{__version__}",
        help="Versioned results directory containing eval outputs.",
    )
    # archive summary에 남길 짧은 메모입니다.
    parser.add_argument("--notes", default="", help="Short note saved in summary.json.")
    # 같은 이름의 archive가 있을 때 덮어쓸지 결정합니다.
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing archive with the same name.")
    # parsing된 argument namespace를 반환합니다.
    return parser.parse_args()


def file_info(path: Path) -> dict[str, Any]:
    # 파일 크기와 수정 시각을 읽기 위해 stat을 가져옵니다.
    stat = path.stat()
    # summary.json에 넣을 파일 metadata를 반환합니다.
    return {
        # POSIX 스타일 path 문자열입니다.
        "path": path.as_posix(),
        # 파일 크기 byte 단위입니다.
        "size_bytes": stat.st_size,
        # 파일 수정 시각입니다.
        "modified_at": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds"),
    }


def copy_optional_file(src: Path, dst: Path) -> dict[str, Any]:
    # 원본 파일이 없으면 archive 실패 대신 missing 상태로 기록합니다.
    if not src.is_file():
        # missing source 정보를 반환합니다.
        return {"status": "missing", "source": src.as_posix()}
    # destination parent 폴더가 없으면 생성합니다.
    dst.parent.mkdir(parents=True, exist_ok=True)
    # metadata를 보존하며 파일을 복사합니다.
    shutil.copy2(src, dst)
    # 복사 결과와 파일 정보를 반환합니다.
    return {"status": "copied", "source": src.as_posix(), "target": dst.as_posix(), **file_info(dst)}


def copy_optional_dir(src: Path, dst: Path, overwrite: bool) -> dict[str, Any]:
    # 원본 폴더가 없으면 archive 실패 대신 missing 상태로 기록합니다.
    if not src.is_dir():
        # missing source 정보를 반환합니다.
        return {"status": "missing", "source": src.as_posix()}
    # 대상 폴더가 이미 있으면 overwrite 정책을 확인합니다.
    if dst.exists():
        # overwrite가 꺼져 있으면 실수로 덮어쓰지 않도록 중단합니다.
        if not overwrite:
            # 사용자가 해결 방법을 알 수 있게 메시지를 줍니다.
            raise SystemExit(f"{dst} already exists. Use --overwrite or choose a different --name.")
        # overwrite가 켜져 있으면 기존 archive 폴더를 삭제합니다.
        remove_tree(dst)
    # 전체 폴더 tree를 복사합니다.
    shutil.copytree(src, dst)
    # 복사된 파일 목록을 수집합니다.
    files = [path for path in dst.rglob("*") if path.is_file()]
    # 복사 결과 요약을 반환합니다.
    return {
        # 복사 성공 상태입니다.
        "status": "copied",
        # 원본 폴더입니다.
        "source": src.as_posix(),
        # 대상 폴더입니다.
        "target": dst.as_posix(),
        # 복사된 파일 개수입니다.
        "file_count": len(files),
        # 복사된 파일 총 크기입니다.
        "total_size_bytes": sum(path.stat().st_size for path in files),
    }


def resolved(path: Path) -> Path:
    return path.resolve()


def ensure_archive_not_live_results(archive_dir: Path, versioned_results_dir: Path) -> None:
    if resolved(archive_dir) == resolved(versioned_results_dir):
        raise SystemExit(
            f"{archive_dir} is the live versioned results directory. "
            "Choose a different --name or --output-root so archive output does not overwrite training artifacts."
        )


def checkpoint_th_source(checkpoint_dir: Path, versioned_results_dir: Path) -> Path:
    synced_checkpoint = versioned_results_dir / "checkpoint.th"
    if synced_checkpoint.is_file():
        return synced_checkpoint
    return checkpoint_dir / "best.pt"


def archive_checkpoint_dir(checkpoint_dir: Path, versioned_results_dir: Path) -> Path:
    versioned_checkpoint_dir = versioned_results_dir / "checkpoints"
    if versioned_checkpoint_dir.is_dir():
        return versioned_checkpoint_dir
    return checkpoint_dir


def copy_prediction_outputs(src: Path, dst: Path) -> dict[str, Any]:
    # sample output 폴더가 없으면 missing 상태로 기록합니다.
    if not src.is_dir():
        # missing source 정보를 반환합니다.
        return {"status": "missing", "source": src.as_posix()}
    # archive root에 바로 복사할 prediction artifact pattern입니다.
    patterns = ("*_pr.wav", "*_pr_spec.png")
    # 복사된 파일 정보를 담을 list입니다.
    copied = []
    # 각 pattern에 대해 파일을 찾습니다.
    for pattern in patterns:
        # pattern에 맞는 파일을 이름순으로 순회합니다.
        for source in sorted(src.glob(pattern)):
            # archive root 아래 같은 파일명으로 저장합니다.
            target = dst / source.name
            # metadata를 보존하며 파일을 복사합니다.
            shutil.copy2(source, target)
            # 복사된 파일 정보를 기록합니다.
            copied.append(file_info(target))
    # prediction artifact 복사 결과를 반환합니다.
    return {
        # 하나라도 복사됐으면 copied, 아니면 missing으로 기록합니다.
        "status": "copied" if copied else "missing",
        # 원본 sample 폴더입니다.
        "source": src.as_posix(),
        # 대상 archive 폴더입니다.
        "target": dst.as_posix(),
        # 복사된 prediction artifact 개수입니다.
        "file_count": len(copied),
        # 복사된 파일별 metadata입니다.
        "files": copied,
    }


def find_latest_fixed_eval_dir(results_dir: Path) -> Path | None:
    preferred = results_dir / "fixed_eval_latest"
    if preferred.is_dir():
        return preferred

    eval_root = results_dir / "eval"
    if not eval_root.is_dir():
        return None
    candidates = sorted(path for path in eval_root.glob("epoch_*") if (path / "fixed_eval_wavs").is_dir())
    if not candidates:
        return None
    return candidates[-1]


def copy_fixed_eval_latest(results_dir: Path, dst: Path, overwrite: bool) -> dict[str, Any]:
    src = find_latest_fixed_eval_dir(results_dir)
    if src is None:
        return {"status": "missing", "source": results_dir.as_posix()}
    if dst.exists():
        if not overwrite:
            raise SystemExit(f"{dst} already exists. Use --overwrite or choose a different --name.")
        remove_tree(dst)
    shutil.copytree(src, dst)
    files = [path for path in dst.rglob("*") if path.is_file()]
    return {
        "status": "copied",
        "source": src.as_posix(),
        "target": dst.as_posix(),
        "file_count": len(files),
        "total_size_bytes": sum(path.stat().st_size for path in files),
    }


def checkpoint_metadata(path: Path) -> dict[str, Any]:
    # checkpoint 파일이 없으면 missing 상태로 기록합니다.
    if not path.is_file():
        # missing checkpoint 정보를 반환합니다.
        return {"status": "missing", "path": path.as_posix()}
    # checkpoint load는 torch가 필요하므로 함수 안에서 import합니다.
    try:
        # PyTorch checkpoint를 읽기 위한 import입니다.
        import torch

        # CPU 기준으로 checkpoint를 읽어 GPU가 없어도 metadata 확인이 가능하게 합니다.
        checkpoint = torch.load(path, map_location="cpu")
    # checkpoint load 실패는 archive 전체 실패가 아니라 metadata error로 기록합니다.
    except Exception as exc:  # pragma: no cover - diagnostic path
        # 에러 타입과 메시지를 summary에 남깁니다.
        return {"status": "error", "path": path.as_posix(), "error": f"{type(exc).__name__}: {exc}"}

    # checkpoint 안에 저장된 config를 가져옵니다.
    config = checkpoint.get("config", {})
    # checkpoint metadata를 사람이 읽기 좋게 요약합니다.
    return {
        # load 성공 상태입니다.
        "status": "loaded",
        # 파일 정보입니다.
        **file_info(path),
        # checkpoint에 들어 있는 key 목록입니다.
        "keys": sorted(checkpoint.keys()),
        # checkpoint epoch입니다.
        "epoch": checkpoint.get("epoch"),
        # checkpoint validation loss입니다.
        "val_loss": checkpoint.get("val_loss"),
        # checkpoint를 만든 framework version입니다.
        "framework_version": checkpoint.get("framework_version"),
        # train config 일부입니다.
        "train_config": config.get("train"),
        # model config 일부입니다.
        "model_config": config.get("model"),
    }


def write_archive_readme(path: Path, summary: dict[str, Any]) -> None:
    # summary에서 checkpoint metadata만 꺼냅니다.
    checkpoints = summary["checkpoints"]
    # README에 쓸 markdown line들을 순서대로 구성합니다.
    lines = [
        # archive 제목입니다.
        f"# {summary['archive_name']} Result Archive",
        # 빈 줄입니다.
        "",
        # archive 생성 시각입니다.
        f"- Created at: `{summary['created_at']}`",
        # archive 시점 project version입니다.
        f"- Project version at archive time: `v{summary['project_version']}`",
        # 사용자가 남긴 메모입니다.
        f"- Notes: {summary['notes'] or '(none)'}",
        # 빈 줄입니다.
        "",
        # checkpoint section 제목입니다.
        "## Checkpoints",
        # 빈 줄입니다.
        "",
    ]
    # 각 checkpoint metadata를 README bullet로 정리합니다.
    for name, meta in checkpoints.items():
        # checkpoint load가 성공한 경우입니다.
        if meta["status"] == "loaded":
            # epoch, val_loss, framework version을 한 줄에 씁니다.
            lines.append(
                f"- `{name}`: epoch `{meta['epoch']}`, val_loss `{meta['val_loss']}`, "
                f"checkpoint framework `v{meta['framework_version']}`"
            )
        # checkpoint가 missing 또는 error인 경우입니다.
        else:
            # 상태만 간단히 씁니다.
            lines.append(f"- `{name}`: {meta['status']}")
    # archive 구성 설명을 추가합니다.
    lines.extend(
        [
            # 빈 줄입니다.
            "",
            # contents section 제목입니다.
            "## Contents",
            # 빈 줄입니다.
            "",
            # best checkpoint 복사본 설명입니다.
            "- `checkpoint.th`: best checkpoint for this result version",
            # predicted wav 설명입니다.
            "- `*_pr.wav`: predicted high-resolution wav files copied from `samples/`",
            # predicted spectrogram 설명입니다.
            "- `*_pr_spec.png`: predicted spectrogram images copied from `samples/`",
            "- `fixed_eval_latest/`: newest fixed p299/p363 eval artifacts, including p363 wav files",
            # checkpoints 폴더 설명입니다.
            "- `checkpoints/`: archived model checkpoints",
            # samples 폴더 설명입니다.
            "- `samples/`: archived wav and spectrogram outputs, if present",
            # configs 폴더 설명입니다.
            "- `configs/`: config used with this archive",
            # project metadata 폴더 설명입니다.
            "- `project_metadata/`: version and changelog snapshot",
            # summary JSON 설명입니다.
            "- `summary.json`: machine-readable archive metadata",
            # 마지막 빈 줄입니다.
            "",
        ]
    )
    # README 파일을 UTF-8로 저장합니다.
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    # command line argument를 읽습니다.
    args = parse_args()
    # archive root/name으로 최종 archive 폴더 경로를 만듭니다.
    archive_dir = Path(args.output_root) / args.name
    versioned_results_dir = Path(args.versioned_results_dir)
    checkpoint_dir = archive_checkpoint_dir(Path(args.checkpoint_dir), versioned_results_dir)
    checkpoint_source = checkpoint_th_source(Path(args.checkpoint_dir), versioned_results_dir)
    ensure_archive_not_live_results(archive_dir, versioned_results_dir)
    # archive 폴더가 이미 있으면 overwrite 정책을 확인합니다.
    if archive_dir.exists():
        # overwrite가 꺼져 있으면 실수로 덮어쓰지 않도록 중단합니다.
        if not args.overwrite:
            # 사용자가 해결 방법을 알 수 있게 메시지를 줍니다.
            raise SystemExit(f"{archive_dir} already exists. Use --overwrite or choose a different --name.")
        # overwrite가 켜져 있으면 기존 archive 폴더를 삭제합니다.
        remove_tree(archive_dir)
    # 새 archive 폴더를 생성합니다.
    archive_dir.mkdir(parents=True)

    # archive에 들어갈 파일/폴더들을 복사하고 결과를 dict로 저장합니다.
    copies = {
        # best checkpoint를 checkpoint.th 이름으로 복사합니다.
        "checkpoint_th": copy_optional_file(
            # 원본 best checkpoint입니다.
            checkpoint_source,
            # archive root에 저장될 checkpoint.th입니다.
            archive_dir / "checkpoint.th",
        ),
        # predicted wav/spec artifact를 archive root에 바로 복사합니다.
        "prediction_outputs": copy_prediction_outputs(Path(args.samples_dir), archive_dir),
        "fixed_eval_latest": copy_fixed_eval_latest(
            versioned_results_dir,
            archive_dir / "fixed_eval_latest",
            args.overwrite,
        ),
        # checkpoints 폴더 전체를 archive합니다.
        "checkpoints": copy_optional_dir(checkpoint_dir, archive_dir / "checkpoints", args.overwrite),
        # samples 폴더 전체를 archive합니다.
        "samples": copy_optional_dir(Path(args.samples_dir), archive_dir / "samples", args.overwrite),
        # config 파일을 archive합니다.
        "config": copy_optional_file(Path(args.config), archive_dir / "configs" / Path(args.config).name),
        # VERSION 파일을 archive합니다.
        "version": copy_optional_file(Path("VERSION"), archive_dir / "project_metadata" / "VERSION"),
        # CHANGELOG 파일을 archive합니다.
        "changelog": copy_optional_file(Path("CHANGELOG.md"), archive_dir / "project_metadata" / "CHANGELOG.md"),
    }

    # summary.json에 저장할 archive metadata입니다.
    summary = {
        # archive 폴더 이름입니다.
        "archive_name": args.name,
        # archive 생성 시각입니다.
        "created_at": current_time(),
        # 현재 project version입니다.
        "project_version": __version__,
        # 사용자가 입력한 메모입니다.
        "notes": args.notes,
        # 복사 작업 결과입니다.
        "copies": copies,
        # 주요 checkpoint metadata입니다.
        "checkpoints": {
            # archive root의 checkpoint.th metadata입니다.
            "checkpoint.th": checkpoint_metadata(archive_dir / "checkpoint.th"),
            # archive checkpoints/best.pt metadata입니다.
            "best.pt": checkpoint_metadata(archive_dir / "checkpoints" / "best.pt"),
            # archive checkpoints/last.pt metadata입니다.
            "last.pt": checkpoint_metadata(archive_dir / "checkpoints" / "last.pt"),
        },
    }

    # summary.json 경로입니다.
    summary_path = archive_dir / "summary.json"
    # summary dict를 사람이 읽기 좋은 JSON으로 저장합니다.
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    # archive README를 생성합니다.
    write_archive_readme(archive_dir / "README.md", summary)
    # archive 완료 위치를 출력합니다.
    print(f"Archived results to: {archive_dir}")


# 이 파일을 직접 실행할 때만 main()을 호출합니다.
if __name__ == "__main__":
    # result archive entrypoint입니다.
    main()
