from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf


DEFAULT_PATTERN = "*_mic1.wav"
DEFAULT_VAL_SPEAKERS = ("p299", "p363")


def _audio_frames(path: Path) -> int:
    return int(sf.info(str(path)).frames)


def _collect_split(
    data_dir: Path,
    speakers: list[str],
    pattern: str,
    limit: int | None,
) -> list[list[str | int]]:
    rows: list[list[str | int]] = []
    for speaker in speakers:
        for path in sorted((data_dir / speaker).glob(pattern)):
            rows.append([path.as_posix(), _audio_frames(path)])
            if limit is not None and len(rows) >= limit:
                return rows
    return rows


def create_metadata(
    data_dir: str,
    target_dir: str,
    json_filename: str,
    pattern: str = DEFAULT_PATTERN,
    val_speakers: tuple[str, ...] = DEFAULT_VAL_SPEAKERS,
    n_samples_limit: int | None = None,
) -> tuple[Path, Path]:
    source = Path(data_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {source}")
    if n_samples_limit is not None and n_samples_limit <= 0:
        raise ValueError("n_samples_limit must be positive")

    speakers = sorted(
        path.name
        for path in source.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    missing_val = sorted(set(val_speakers) - set(speakers))
    if missing_val:
        raise ValueError(f"Missing validation speakers: {missing_val}")
    train_speakers = [speaker for speaker in speakers if speaker not in val_speakers]
    validation_speakers = [speaker for speaker in speakers if speaker in val_speakers]

    train_rows = _collect_split(source, train_speakers, pattern, n_samples_limit)
    validation_rows = _collect_split(source, validation_speakers, pattern, n_samples_limit)
    if not train_rows or not validation_rows:
        raise ValueError(
            f"No metadata rows found with pattern={pattern!r}: "
            f"train={len(train_rows)}, val={len(validation_rows)}"
        )

    target = Path(target_dir)
    train_path = target / "tr" / f"{json_filename}.json"
    validation_path = target / "val" / f"{json_filename}.json"
    train_path.parent.mkdir(parents=True, exist_ok=True)
    validation_path.parent.mkdir(parents=True, exist_ok=True)
    train_path.write_text(json.dumps(train_rows, indent=4), encoding="utf-8")
    validation_path.write_text(json.dumps(validation_rows, indent=4), encoding="utf-8")
    print(
        f"Created {train_path} ({len(train_rows):,} files) and "
        f"{validation_path} ({len(validation_rows):,} files)."
    )
    return train_path, validation_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create deterministic LR/HR wav metadata.")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--target_dir", required=True)
    parser.add_argument("--json_filename", required=True)
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    parser.add_argument("--val_speakers", nargs="+", default=list(DEFAULT_VAL_SPEAKERS))
    parser.add_argument("--n_samples_limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    create_metadata(
        data_dir=args.data_dir,
        target_dir=args.target_dir,
        json_filename=args.json_filename,
        pattern=args.pattern,
        val_speakers=tuple(args.val_speakers),
        n_samples_limit=args.n_samples_limit,
    )


if __name__ == "__main__":
    main()
