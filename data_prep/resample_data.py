from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import sox


TELEPHONE_SAMPLE_RATE = 8_000
TELEPHONE_LOW_HZ = 300.0
TELEPHONE_HIGH_HZ = 3_400.0
TELEPHONE_TRANSITION_HZ = (100.0, 200.0)
TELEPHONE_STOP_BAND_ATTENUATION_DB = 80.0


def _validate_bandpass(target_sr: int, low_hz: float, high_hz: float) -> None:
    if target_sr <= 0:
        raise ValueError(f"target_sr must be positive, got {target_sr}")
    if not 0 < low_hz < high_hz:
        raise ValueError(
            f"Expected 0 < low_hz < high_hz, got low={low_hz}, high={high_hz}"
        )
    nyquist_hz = target_sr / 2
    if high_hz >= nyquist_hz:
        raise ValueError(
            f"Band-pass upper edge must be below Nyquist ({nyquist_hz:g} Hz), "
            f"got {high_hz:g} Hz"
        )


def _build_transformer(target_sr: int, apply_telephone_bandpass: bool) -> sox.Transformer:
    transformer = sox.Transformer()
    if apply_telephone_bandpass:
        _validate_bandpass(target_sr, TELEPHONE_LOW_HZ, TELEPHONE_HIGH_HZ)
        # Restrict the source to the telephone passband before downsampling.
        transformer.sinc(
            filter_type="pass",
            cutoff_freq=[TELEPHONE_LOW_HZ, TELEPHONE_HIGH_HZ],
            stop_band_attenuation=TELEPHONE_STOP_BAND_ATTENUATION_DB,
            transition_bw=list(TELEPHONE_TRANSITION_HZ),
            phase_response=50,
        )
    # pysox applies the requested output-rate conversion after the explicit effects.
    transformer.set_output_format(rate=target_sr)
    return transformer


def resample_subdir(
    data_dir: str,
    data_subdir: str,
    out_dir: str,
    target_sr: int,
    apply_telephone_bandpass: bool,
    overwrite: bool,
) -> tuple[str, int, int]:
    transformer = _build_transformer(target_sr, apply_telephone_bandpass)
    input_subdir = Path(data_dir) / data_subdir
    output_subdir = Path(out_dir) / data_subdir
    output_subdir.mkdir(parents=True, exist_ok=True)

    input_paths = sorted(
        path
        for path in input_subdir.iterdir()
        if path.is_file() and path.suffix.lower() == ".wav"
    )
    converted = 0
    skipped = 0
    for input_path in input_paths:
        output_path = output_subdir / input_path.name
        if output_path.is_file() and not overwrite:
            skipped += 1
            continue
        if output_path.is_file():
            output_path.unlink()
        transformer.build_file(
            input_filepath=str(input_path),
            output_filepath=str(output_path),
        )
        converted += 1
    return data_subdir, converted, skipped


def _run_resample_job(
    job: tuple[str, str, str, int, bool, bool],
) -> tuple[str, int, int]:
    return resample_subdir(*job)


def _format_duration(seconds: float) -> str:
    if seconds == float("inf"):
        return "unknown"
    seconds = max(int(round(seconds)), 0)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h {minutes:02d}m {seconds:02d}s"
    return f"{minutes:d}m {seconds:02d}s"


def resample_data(
    data_dir: str,
    out_dir: str,
    target_sr: int,
    apply_telephone_bandpass: bool | None = None,
    overwrite: bool = False,
    workers: int | None = None,
) -> None:
    input_root = Path(data_dir)
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_root}")

    if apply_telephone_bandpass is None:
        apply_telephone_bandpass = target_sr == TELEPHONE_SAMPLE_RATE
    if apply_telephone_bandpass:
        if target_sr != TELEPHONE_SAMPLE_RATE:
            raise ValueError(
                "The telephone band-pass preset is defined only for target_sr=8000, "
                f"got target_sr={target_sr}"
            )
        _validate_bandpass(target_sr, TELEPHONE_LOW_HZ, TELEPHONE_HIGH_HZ)

    subdirs = sorted(
        path.name
        for path in input_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if not subdirs:
        raise ValueError(f"No speaker subdirectories found in {input_root}")

    wav_counts = {
        subdir: sum(
            1
            for path in (input_root / subdir).iterdir()
            if path.is_file() and path.suffix.lower() == ".wav"
        )
        for subdir in subdirs
    }
    subdirs = [subdir for subdir in subdirs if wav_counts[subdir] > 0]
    total_wavs = sum(wav_counts[subdir] for subdir in subdirs)
    if total_wavs == 0:
        raise ValueError(f"No wav files found under speaker subdirectories in {input_root}")

    print(
        "Telephone band-pass: "
        + (
            f"enabled ({TELEPHONE_LOW_HZ:g}-{TELEPHONE_HIGH_HZ:g} Hz)"
            if apply_telephone_bandpass
            else "disabled"
        )
    )
    print(
        f"Found {total_wavs:,} wav files in {len(subdirs):,} speaker directories. "
        f"Overwrite: {'enabled' if overwrite else 'disabled'}"
    )
    jobs = [
        (data_dir, subdir, out_dir, target_sr, apply_telephone_bandpass, overwrite)
        for subdir in subdirs
    ]
    processed_wavs = 0
    converted_wavs = 0
    skipped_wavs = 0
    started_at = perf_counter()
    with Pool(processes=workers) as pool:
        for completed_speakers, (subdir, converted, skipped) in enumerate(
            pool.imap_unordered(_run_resample_job, jobs),
            start=1,
        ):
            speaker_wavs = converted + skipped
            processed_wavs += speaker_wavs
            converted_wavs += converted
            skipped_wavs += skipped
            elapsed = perf_counter() - started_at
            rate = processed_wavs / elapsed if elapsed > 0 else 0.0
            remaining = total_wavs - processed_wavs
            eta = remaining / rate if rate > 0 else float("inf")
            progress = 100.0 * processed_wavs / total_wavs
            print(
                f"[{processed_wavs:,}/{total_wavs:,} | {progress:6.2f}%] "
                f"speakers {completed_speakers}/{len(subdirs)} | {subdir} | "
                f"converted={converted:,}, skipped={skipped:,} | "
                f"{rate:.1f} files/s | ETA {_format_duration(eta)}",
                flush=True,
            )
    elapsed = perf_counter() - started_at
    print(
        f"Completed {total_wavs:,} files in {_format_duration(elapsed)}: "
        f"converted={converted_wavs:,}, skipped={skipped_wavs:,}."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Resample a speaker-organized wav dataset. A 300-3400 Hz telephone "
            "band-pass is enabled automatically when target_sr is 8000."
        )
    )
    parser.add_argument(
        "--data_dir",
        default="./wav48_silence_trimmed/",
        help="directory containing speaker subdirectories",
    )
    parser.add_argument(
        "--out_dir",
        default="./data_prep/VCTK48/8k",
        help="directory in which to write resampled speaker subdirectories",
    )
    parser.add_argument("--target_sr", type=int, default=TELEPHONE_SAMPLE_RATE)
    parser.add_argument(
        "--disable_telephone_bandpass",
        action="store_true",
        help="disable the automatic 300-3400 Hz filter for an 8 kHz target",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing output wav files instead of skipping them",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="number of worker processes (default: system multiprocessing default)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_telephone_bandpass = (
        args.target_sr == TELEPHONE_SAMPLE_RATE
        and not args.disable_telephone_bandpass
    )
    print(args)
    resample_data(
        args.data_dir,
        args.out_dir,
        args.target_sr,
        apply_telephone_bandpass=apply_telephone_bandpass,
        overwrite=args.overwrite,
        workers=args.workers,
    )
    print(f"Done resampling to {args.target_sr} Hz.")


if __name__ == "__main__":
    main()
