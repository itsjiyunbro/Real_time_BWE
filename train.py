from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from aero.dataset import BWEDataset
from aero.discriminators import (
    build_discriminator,
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
    set_requires_grad,
)
from aero.losses import compute_bwe_loss
from aero.metrics import log_spectral_distance, run_visqol_batch, save_eval_triplets
from aero.model import build_model
from aero.stft import spectral_upsampling_configs
from aero.utils import (
    copy_to_versioned_results,
    current_time,
    ensure_dir,
    get_device,
    load_config,
    log_with_time,
    remove_tree,
    save_checkpoint,
    set_seed,
    versioned_results_dir,
)


DEFAULT_PROGRESS_LOGS_PER_EPOCH = 5


LOG_FIELDS = [
    "epoch",
    "global_step",
    "train_batches",
    "train_total",
    "train_recon_total",
    "train_mrstft",
    "train_mrstft_sc",
    "train_mrstft_log_mag",
    "train_complex_l1",
    "train_waveform_l1",
    "train_adv_g",
    "train_feature_matching",
    "train_feature_matching_weighted",
    "train_disc_total",
    "train_disc_real",
    "train_disc_fake",
    "val_batches",
    "val_total",
    "val_mrstft",
    "val_mrstft_sc",
    "val_mrstft_log_mag",
    "val_complex_l1",
    "val_waveform_l1",
    "val_lsd",
    "val_fixed_eval_examples",
    "val_fixed_eval_lsd",
    "val_visqol",
    "val_visqol_status",
]


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


class HistoryLogger:
    def __init__(self, path: Path, append: bool = False) -> None:
        self.path = path
        self.data: dict[str, Any]
        if append and path.is_file():
            try:
                self.data = json.loads(path.read_text(encoding="utf-8"))
                self.data.setdefault("events", [])
                self.data["resumed_at"] = current_time()
            except (OSError, json.JSONDecodeError):
                self.data = {"created_at": current_time(), "timezone": "Asia/Seoul", "events": []}
        else:
            self.data = {
                "created_at": current_time(),
                "timezone": "Asia/Seoul",
                "events": [],
            }
        self.flush()

    def append(self, event: dict[str, Any]) -> None:
        row = {"time": current_time(), **event}
        self.data["events"].append(json_safe(row))
        self.flush()

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")


def log_event(history: HistoryLogger, message: str, phase: str = "Info", **fields: Any) -> None:
    log_with_time(message)
    history.append({"phase": phase, "message": message, **fields})


def progress_targets(total: int, parts: int) -> set[int]:
    if total <= 0:
        return set()
    interval = max(1, total // max(1, parts))
    return {min(total, interval * index) for index in range(1, parts + 1)}


def limited_batches(loader: DataLoader, max_batches: int | None) -> int:
    total = len(loader)
    if max_batches:
        return min(total, int(max_batches))
    return total


def log_progress(
    history: HistoryLogger,
    phase: str,
    epoch: int,
    current: int,
    total: int,
    started_at: float,
    total_loss: float,
    metrics: dict[str, float | str],
    global_step: int | None = None,
) -> None:
    elapsed = max(time.perf_counter() - started_at, 1e-9)
    it_per_sec = current / elapsed
    message = (
        f"{phase} | Epoch {epoch} | {current}/{total} | "
        f"{it_per_sec:.1f} it/sec | Total_loss {total_loss:.5f}"
    )
    payload: dict[str, Any] = {
        "epoch": epoch,
        "current": current,
        "total": total,
        "it_per_sec": it_per_sec,
        "total_loss": total_loss,
        "metrics": metrics,
    }
    if global_step is not None:
        payload["global_step"] = global_step
    log_event(history, message, phase=phase, **payload)


def format_eval_summary(epoch: int, metrics: dict[str, float | str]) -> str:
    parts = [f"Eval | Epoch {epoch} | Summary"]
    if "total" in metrics and isinstance(metrics["total"], (int, float)):
        parts.append(f"Total_loss {float(metrics['total']):.5f}")
    if "lsd" in metrics and isinstance(metrics["lsd"], (int, float)):
        parts.append(f"LSD {float(metrics['lsd']):.5f}")
    if "fixed_eval_lsd" in metrics and isinstance(metrics["fixed_eval_lsd"], (int, float)):
        parts.append(f"Fixed_LSD {float(metrics['fixed_eval_lsd']):.5f}")
    if "visqol" in metrics and isinstance(metrics["visqol"], (int, float)):
        parts.append(f"ViSQOL {float(metrics['visqol']):.5f}")
    return " | ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the AERO BWE generator.")
    parser.add_argument("--config", default="configs/main_config.yaml")
    parser.add_argument("--epochs", type=int, help="Override train.epochs from config.")
    parser.add_argument("--eval-every-epochs", type=int, help="Override train.eval_every_epochs from config.")
    parser.add_argument("--max-train-steps", type=int, help="Optional debug limit for train steps.")
    parser.add_argument("--max-val-batches", type=int, help="Optional debug limit for validation batches.")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="last",
        help="Resume from a checkpoint path. Without a value, uses checkpoint_dir/last.pt.",
    )
    parser.add_argument("--restart", action="store_true", help="Ignore checkpoint_dir/last.pt and start from epoch 1.")
    args = parser.parse_args()
    if args.restart and args.resume is not None:
        parser.error("--restart cannot be used together with --resume")
    return args


def make_dataset(config: dict, split: str) -> BWEDataset:
    data_cfg = config["data"]
    split_name = data_cfg["train_split"] if split == "train" else data_cfg["val_split"]
    return BWEDataset(
        egs_dir=data_cfg["egs_dir"],
        split=split_name,
        lr_json=data_cfg["lr_json"],
        hr_json=data_cfg["hr_json"],
        lr_sample_rate=data_cfg["lr_sample_rate"],
        hr_sample_rate=data_cfg["hr_sample_rate"],
        segment_seconds=data_cfg["segment_seconds"],
        audio_config=config["audio"],
    )


def make_audio_configs(config: dict) -> tuple[dict, dict]:
    data_cfg = config["data"]
    return spectral_upsampling_configs(
        config["audio"],
        lr_sample_rate=data_cfg["lr_sample_rate"],
        hr_sample_rate=data_cfg["hr_sample_rate"],
    )


def average_metrics(total: dict[str, float], count: int) -> dict[str, float]:
    if count == 0:
        return {}
    return {key: value / count for key, value in total.items()}


def add_metrics(total: dict[str, float], metrics: dict[str, float]) -> None:
    for key, value in metrics.items():
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            total[key] = total.get(key, 0.0) + float(value)


def select_fixed_eval_indices(dataset: BWEDataset, speakers: list[str], examples_per_speaker: int) -> list[int]:
    selected: list[int] = []  # Store dataset indexes in deterministic order.
    counts = {speaker: 0 for speaker in speakers}  # Track how many examples each speaker contributes.
    for index, (key, _lr_path, _hr_path) in enumerate(dataset.items):  # Scan sorted validation items.
        speaker = key.replace("\\", "/").split("/", 1)[0]  # Extract speaker id from pair key.
        if speaker not in counts:  # Ignore speakers outside the fixed eval set.
            continue
        if counts[speaker] >= examples_per_speaker:  # Skip after the requested speaker quota.
            continue
        selected.append(index)  # Keep this validation item.
        counts[speaker] += 1  # Update speaker quota count.

    missing = {speaker: examples_per_speaker - count for speaker, count in counts.items() if count < examples_per_speaker}
    if missing:  # Fail clearly if the metadata cannot provide the requested fixed set.
        raise ValueError(f"Not enough fixed eval samples: missing={missing}")
    return selected  # Return p299 first, then p363 with current sorted metadata.


def write_fixed_eval_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)  # Ensure the eval directory exists.
    fieldnames = ["index", "speaker", "key", "lsd", "lr_wav", "hr_wav", "pr_wav"]  # Stable manifest schema.
    with path.open("w", newline="", encoding="utf-8") as f:  # Rewrite manifest for this epoch.
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")  # Build CSV writer.
        writer.writeheader()  # Write column names.
        writer.writerows(rows)  # Write one row per fixed sample.


def mirror_directory(source: Path, target: Path) -> Path:
    if target.exists():
        remove_tree(target)
    shutil.copytree(source, target)
    return target


def sync_fixed_eval_latest(eval_dir: Path) -> tuple[Path, Path]:
    """Mirror the newest fixed-eval artifacts to stable results and samples paths."""
    results_latest_dir = mirror_directory(eval_dir, versioned_results_dir() / "fixed_eval_latest")
    samples_latest_dir = mirror_directory(eval_dir, Path("samples") / "fixed_eval_latest")
    return results_latest_dir, samples_latest_dir


def append_epoch_log(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    extras = sorted(key for key in row if key not in LOG_FIELDS)
    fieldnames = LOG_FIELDS + extras
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def format_metric_line(prefix: str, metrics: dict[str, float]) -> str:
    keys = ["total", "mrstft", "mrstft_sc", "mrstft_log_mag", "complex_l1", "waveform_l1", "lsd", "fixed_eval_lsd", "visqol"]
    parts = [prefix]
    for key in keys:
        if key in metrics and metrics[key] is not None and math.isfinite(float(metrics[key])):
            parts.append(f"{key}={float(metrics[key]):.5f}")
    return " ".join(parts)


def resolve_resume_path(args: argparse.Namespace, config: dict, ckpt_dir: Path) -> tuple[Path | None, bool]:
    if args.restart:
        return None, False
    if args.resume is not None:
        return (ckpt_dir / "last.pt" if args.resume == "last" else Path(args.resume)), True
    resume_path = config["train"].get("resume_path")
    if resume_path:
        return Path(resume_path), True
    if config["train"].get("auto_resume", True):
        path = ckpt_dir / "last.pt"
        return (path, False) if path.is_file() else (None, False)
    return None, False


def checkpoint_val_loss(path: Path, device: torch.device) -> float:
    if not path.is_file():
        return float("inf")
    try:
        checkpoint = torch.load(path, map_location=device)
        value = float(checkpoint.get("val_loss", float("inf")))
    except Exception:
        return float("inf")
    return value if math.isfinite(value) else float("inf")


def load_training_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    discriminator: torch.nn.Module | None,
    discriminator_optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    train_batches_per_epoch: int,
    best_path: Path,
    history: HistoryLogger,
) -> tuple[int, int, float, float]:
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if discriminator is not None and "discriminator_state_dict" in checkpoint:
        discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
    elif discriminator is not None:
        log_event(history, "Resume checkpoint has no discriminator state; discriminator starts fresh.", phase="Warning")
    if discriminator_optimizer is not None and "discriminator_optimizer_state_dict" in checkpoint:
        discriminator_optimizer.load_state_dict(checkpoint["discriminator_optimizer_state_dict"])
    elif discriminator_optimizer is not None:
        log_event(history, "Resume checkpoint has no discriminator optimizer state; discriminator optimizer starts fresh.", phase="Warning")

    completed_epoch = int(checkpoint.get("epoch", 0))
    start_epoch = completed_epoch + 1
    global_step = int(checkpoint.get("global_step", completed_epoch * train_batches_per_epoch))
    last_val = float(checkpoint.get("val_loss", float("nan")))
    stored_best_val = checkpoint.get("best_val")
    best_val = float(stored_best_val) if stored_best_val is not None else checkpoint_val_loss(best_path, device)
    if not math.isfinite(best_val):
        best_val = checkpoint_val_loss(best_path, device)
    log_event(
        history,
        f"Resumed from checkpoint: {path} | next_epoch={start_epoch} | global_step={global_step}",
        phase="Resume",
        checkpoint=path,
        completed_epoch=completed_epoch,
        next_epoch=start_epoch,
        global_step=global_step,
        last_val=last_val,
        best_val=best_val,
    )
    return start_epoch, global_step, last_val, best_val


def adversarial_enabled(config: dict) -> bool:
    adv_cfg = config.get("loss", {}).get("adversarial", {})  # Read adversarial loss config.
    return bool(adv_cfg.get("enabled", False))  # Use explicit opt-in.


def update_with_adversarial_loss(
    model: torch.nn.Module,
    discriminator: torch.nn.Module | None,
    optimizer: torch.optim.Optimizer,
    discriminator_optimizer: torch.optim.Optimizer | None,
    lr_spec: torch.Tensor,
    hr_spec: torch.Tensor,
    hr_wav: torch.Tensor,
    audio_config: dict,
    config: dict,
) -> dict[str, float]:
    pred_spec = model(lr_spec)  # Predict normalized HR spectrogram.
    recon_loss, loss_info, pred_wav = compute_bwe_loss(
        pred_spec,
        hr_spec,
        hr_wav,
        audio_config=audio_config,
        loss_config=config.get("loss", {}),
        return_pred_wav=True,
    )
    loss_info["recon_total"] = loss_info["total"]  # Preserve reconstruction loss before GAN terms.
    generator_loss = recon_loss  # Start from reconstruction objective.

    adv_cfg = config.get("loss", {}).get("adversarial", {})  # Read adversarial settings.
    if discriminator is not None and discriminator_optimizer is not None and adv_cfg.get("enabled", False):
        discriminator.train()  # Keep discriminator in train mode.
        set_requires_grad(discriminator, True)  # Enable discriminator gradients for D step.
        discriminator_optimizer.zero_grad(set_to_none=True)  # Clear stale D gradients.
        real_outputs = discriminator(hr_wav)  # Score real HR waveform.
        fake_outputs = discriminator(pred_wav.detach())  # Score detached generated waveform.
        disc_loss, disc_info = discriminator_hinge_loss(real_outputs, fake_outputs)  # Compute D hinge loss.
        disc_loss.backward()  # Backpropagate only through discriminator.
        discriminator_optimizer.step()  # Update discriminator parameters.

        set_requires_grad(discriminator, False)  # Freeze D parameters for G step.
        fake_outputs_for_g = discriminator(pred_wav)  # Re-score fake waveform with current D.
        with torch.no_grad():  # Real features are targets for feature matching.
            real_outputs_for_g = discriminator(hr_wav)  # Compute detached real features.
        adv_g = generator_hinge_loss(fake_outputs_for_g)  # Compute summed generator hinge loss.
        feature_loss = feature_matching_loss(
            real_outputs_for_g,
            fake_outputs_for_g,
            n_layers=int(config.get("discriminator", {}).get("n_layers", 4)),
            num_D=int(config.get("discriminator", {}).get("num_D", 3)),
        )
        feature_weight = float(adv_cfg.get("features_loss_lambda", 100.0))  # Apply official feature lambda.
        weighted_feature_loss = feature_weight * feature_loss  # Scale feature matching term.
        if adv_cfg.get("only_features_loss", False):  # Optional ablation mode.
            generator_loss = weighted_feature_loss  # Train only with feature matching.
        elif adv_cfg.get("only_adversarial_loss", False):  # Optional ablation mode.
            generator_loss = adv_g  # Train only with adversarial loss.
        else:
            generator_loss = recon_loss + adv_g + weighted_feature_loss  # Combine official generator terms.

        loss_info.update(disc_info)  # Log discriminator terms.
        loss_info["adv_g"] = float(adv_g.detach().cpu())  # Log generator hinge term.
        loss_info["feature_matching"] = float(feature_loss.detach().cpu())  # Log unweighted feature loss.
        loss_info["feature_matching_weighted"] = float(weighted_feature_loss.detach().cpu())  # Log weighted feature loss.
        loss_info["features_loss_lambda"] = feature_weight  # Log feature loss lambda.
        set_requires_grad(discriminator, True)  # Restore D gradients for the next batch.

    optimizer.zero_grad(set_to_none=True)  # Clear generator gradients.
    generator_loss.backward()  # Backpropagate through generator objective.
    optimizer.step()  # Update generator parameters.
    loss_info["total"] = float(generator_loss.detach().cpu())  # Log final generator objective.
    return loss_info  # Return scalar metrics for accumulation.


def run_validation(
    model: torch.nn.Module,
    loader: DataLoader,
    fixed_loader: DataLoader | None,
    config: dict,
    device: torch.device,
    output_audio_config: dict,
    epoch: int,
    history: HistoryLogger,
) -> dict[str, float | str]:
    model.eval()
    loss_totals: dict[str, float] = {}
    lsd_values: list[float] = []
    batches = 0
    max_batches = config["train"].get("max_val_batches")
    metrics_cfg = config.get("metrics", {})
    lsd_cfg = metrics_cfg.get("lsd", {})
    visqol_cfg = metrics_cfg.get("visqol", {})
    eval_dir = versioned_results_dir() / "eval" / f"epoch_{epoch:04d}"
    fixed_rows: list[dict[str, object]] = []
    eval_total_batches = limited_batches(loader, max_batches)
    eval_targets = progress_targets(
        eval_total_batches,
        int(config["train"].get("progress_logs_per_epoch", DEFAULT_PROGRESS_LOGS_PER_EPOCH)),
    )
    eval_started_at = time.perf_counter()

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            lr_spec = batch["lr_spec"].to(device)
            hr_spec = batch["hr_spec"].to(device)
            hr_wav = batch["hr_wav"].to(device)

            pred_spec = model(lr_spec)
            loss, loss_info, pred_wav = compute_bwe_loss(
                pred_spec,
                hr_spec,
                hr_wav,
                audio_config=output_audio_config,
                loss_config=config.get("loss", {}),
                return_pred_wav=True,
            )
            add_metrics(loss_totals, loss_info)
            batches += 1

            if lsd_cfg.get("enabled", True):
                lsd = log_spectral_distance(
                    pred_wav,
                    hr_wav,
                    n_fft=int(lsd_cfg.get("n_fft", 2048)),
                    hop_length=int(lsd_cfg.get("hop_length", 512)),
                    win_length=int(lsd_cfg.get("win_length", 2048)),
                )
                lsd_values.append(float(lsd.detach().cpu()))

            if batches in eval_targets:
                running_metrics: dict[str, float | str] = average_metrics(loss_totals, batches)
                if lsd_values:
                    running_metrics["lsd"] = sum(lsd_values) / len(lsd_values)
                total_loss = float(running_metrics.get("total", loss_info["total"]))
                log_progress(history, "Eval", epoch, batches, eval_total_batches, eval_started_at, total_loss, running_metrics)

            if max_batches and batch_idx >= max_batches:
                break

    metrics: dict[str, float | str] = average_metrics(loss_totals, batches)
    metrics["batches"] = float(batches)
    if lsd_values:
        metrics["lsd"] = sum(lsd_values) / len(lsd_values)
    if fixed_loader is not None:
        fixed_pairs: list[tuple[Path, Path]] = []  # Store fixed HR/PR pairs for ViSQOL.
        fixed_lsd_values: list[float] = []  # Track LSD on the fixed listening set.
        fixed_count = 0  # Count fixed examples saved for this epoch.
        with torch.no_grad():
            for batch in fixed_loader:  # Run the same fixed p299/p363 samples each eval epoch.
                lr_spec = batch["lr_spec"].to(device)  # Move LR spectrogram to device.
                hr_spec = batch["hr_spec"].to(device)  # Move HR spectrogram to device.
                hr_wav = batch["hr_wav"].to(device)  # Move HR wav to device.
                lr_wav = batch["lr_wav"]  # Keep LR wav on CPU for writing.
                pred_spec = model(lr_spec)  # Predict HR spectrogram.
                _loss, _loss_info, pred_wav = compute_bwe_loss(
                    pred_spec,
                    hr_spec,
                    hr_wav,
                    audio_config=output_audio_config,
                    loss_config=config.get("loss", {}),
                    return_pred_wav=True,
                )
                batch_lsd_values: list[float] | None = []  # Store per-sample fixed LSD.
                if lsd_cfg.get("enabled", True):
                    for sample_idx in range(pred_wav.shape[0]):  # Compute LSD per fixed sample.
                        sample_lsd = log_spectral_distance(
                            pred_wav[sample_idx],
                            hr_wav[sample_idx],
                            n_fft=int(lsd_cfg.get("n_fft", 2048)),
                            hop_length=int(lsd_cfg.get("hop_length", 512)),
                            win_length=int(lsd_cfg.get("win_length", 2048)),
                        )
                        value = float(sample_lsd.detach().cpu())  # Convert tensor metric to float.
                        batch_lsd_values.append(value)  # Keep batch-local LSD for manifest.
                        fixed_lsd_values.append(value)  # Keep global fixed set LSD.
                else:
                    batch_lsd_values = None  # Leave fixed manifest LSD blank when disabled.

                pairs, rows, fixed_count = save_eval_triplets(
                    eval_dir / "fixed_eval_wavs",
                    list(batch["key"]),
                    lr_wav,
                    hr_wav,
                    pred_wav,
                    lr_sample_rate=int(config["data"]["lr_sample_rate"]),
                    hr_sample_rate=int(config["data"]["hr_sample_rate"]),
                    start_index=fixed_count,
                    lsd_values=batch_lsd_values,
                )
                fixed_pairs.extend(pairs)  # Add pairs for one ViSQOL batch run.
                fixed_rows.extend(rows)  # Add rows for fixed_eval_metrics.csv.

        write_fixed_eval_manifest(eval_dir / "fixed_eval_metrics.csv", fixed_rows)  # Save fixed sample manifest.
        metrics["fixed_eval_examples"] = float(fixed_count)  # Log fixed set size.
        if fixed_lsd_values:
            metrics["fixed_eval_lsd"] = sum(fixed_lsd_values) / len(fixed_lsd_values)  # Log fixed mean LSD.
    else:
        fixed_pairs = []  # No fixed set means no ViSQOL pairs.

    if visqol_cfg.get("enabled", True):
        visqol_score, visqol_status = run_visqol_batch(fixed_pairs, visqol_cfg, eval_dir)
        metrics["visqol_status"] = visqol_status
        if visqol_score is not None:
            metrics["visqol"] = visqol_score
    if fixed_rows:
        sync_fixed_eval_latest(eval_dir)
    model.train()
    return metrics


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    if args.eval_every_epochs is not None:
        config["train"]["eval_every_epochs"] = args.eval_every_epochs
    if args.max_train_steps is not None:
        config["train"]["max_train_steps"] = args.max_train_steps
    if args.max_val_batches is not None:
        config["train"]["max_val_batches"] = args.max_val_batches

    ckpt_dir = ensure_dir(config["train"]["checkpoint_dir"])
    resume_path, resume_required = resolve_resume_path(args, config, ckpt_dir)
    history_path = versioned_results_dir() / "history.json"
    history = HistoryLogger(history_path, append=resume_path is not None and resume_path.is_file())
    log_event(history, f"History file: {history_path}", path=history_path)
    if args.restart:
        log_event(history, "Restart requested; ignoring existing checkpoints.", phase="Resume")
    elif resume_path is not None and not resume_path.is_file():
        message = f"Resume checkpoint not found: {resume_path}"
        if resume_required:
            raise FileNotFoundError(message)
        log_event(history, f"{message}; starting from epoch 1.", phase="Resume", checkpoint=resume_path)

    set_seed(config["seed"])
    device = get_device(config["device"])
    lr_audio_config, hr_audio_config = make_audio_configs(config)
    log_event(history, f"Using device: {device}", device=str(device))
    log_event(
        history,
        "Spectral upsampling "
        f"lr_hop={lr_audio_config['hop_length']} lr_win={lr_audio_config['win_length']} "
        f"hr_hop={hr_audio_config['hop_length']} hr_win={hr_audio_config['win_length']}",
        lr_audio_config=lr_audio_config,
        hr_audio_config=hr_audio_config,
    )

    train_set = make_dataset(config, "train")
    val_set = make_dataset(config, "val")
    log_event(history, f"Train pairs: {len(train_set)}", train_pairs=len(train_set))
    log_event(history, f"Val pairs: {len(val_set)}", val_pairs=len(val_set))

    train_loader = DataLoader(
        train_set,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        num_workers=config["data"]["num_workers"],
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"],
        pin_memory=device.type == "cuda",
    )
    fixed_eval_cfg = config.get("metrics", {}).get("fixed_eval", {})  # Read fixed listening-set config.
    fixed_eval_loader: DataLoader | None = None  # Default to no fixed-eval loader.
    if fixed_eval_cfg.get("enabled", True):  # Build p299/p363 fixed evaluation subset.
        fixed_speakers = list(fixed_eval_cfg.get("speakers", ["p299", "p363"]))  # Use configured speakers.
        fixed_per_speaker = int(fixed_eval_cfg.get("examples_per_speaker", 10))  # Use configured quota.
        fixed_indices = select_fixed_eval_indices(val_set, fixed_speakers, fixed_per_speaker)  # Select stable items.
        fixed_eval_loader = DataLoader(
            Subset(val_set, fixed_indices),
            batch_size=config["train"]["batch_size"],
            shuffle=False,
            num_workers=config["data"]["num_workers"],
            pin_memory=device.type == "cuda",
        )
        fixed_keys = [val_set.items[index][0] for index in fixed_indices]  # Collect selected keys for logging.
        log_event(
            history,
            f"Fixed eval pairs: {len(fixed_indices)} ({', '.join(fixed_keys[:3])}, ...)",
            fixed_eval_pairs=len(fixed_indices),
            fixed_eval_preview=fixed_keys[:3],
        )

    model = build_model(config["model"]).to(device)
    use_adversarial = adversarial_enabled(config)  # Decide whether to build MSD.
    discriminator = build_discriminator(config.get("discriminator", {})).to(device) if use_adversarial else None
    if discriminator is not None:  # Report adversarial training mode.
        log_event(history, "Using MSD adversarial + feature matching loss")

    beta2 = config["train"].get("beta2", 0.999)  # Match official Adam beta2 config.
    if config["train"].get("optimizer", "adam") == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["train"]["learning_rate"],
            betas=(0.9, beta2),
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["train"]["learning_rate"])
    discriminator_optimizer: torch.optim.Optimizer | None = None
    if discriminator is not None:
        discriminator_optimizer = torch.optim.Adam(
            discriminator.parameters(),
            lr=config["train"].get("discriminator_learning_rate", config["train"]["learning_rate"]),
            betas=(0.9, beta2),
        )

    log_path = versioned_results_dir() / "train_log.csv"
    best_val = float("inf")
    last_val = float("nan")
    global_step = 0
    eval_every = int(config["train"].get("eval_every_epochs", 5))
    epochs = int(config["train"]["epochs"])
    progress_logs_per_epoch = int(config["train"].get("progress_logs_per_epoch", DEFAULT_PROGRESS_LOGS_PER_EPOCH))
    start_epoch = 1
    if resume_path is not None and resume_path.is_file():
        start_epoch, global_step, last_val, best_val = load_training_checkpoint(
            resume_path,
            model,
            optimizer,
            discriminator,
            discriminator_optimizer,
            device,
            len(train_loader),
            ckpt_dir / "best.pt",
            history,
        )
    if start_epoch > epochs:
        log_event(
            history,
            f"Checkpoint already reached target epochs: start_epoch={start_epoch}, target_epochs={epochs}.",
            phase="Resume",
            start_epoch=start_epoch,
            target_epochs=epochs,
        )
        return

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_totals: dict[str, float] = {}
        train_batches = 0
        max_steps = config["train"].get("max_train_steps")
        train_total_batches = len(train_loader)
        if max_steps:
            train_total_batches = min(train_total_batches, max(0, int(max_steps) - global_step))
        train_targets = progress_targets(train_total_batches, progress_logs_per_epoch)
        train_started_at = time.perf_counter()

        for batch_idx, batch in enumerate(train_loader, start=1):
            global_step += 1
            lr_spec = batch["lr_spec"].to(device)
            hr_spec = batch["hr_spec"].to(device)
            hr_wav = batch["hr_wav"].to(device)

            loss_info = update_with_adversarial_loss(
                model,
                discriminator,
                optimizer,
                discriminator_optimizer,
                lr_spec,
                hr_spec,
                hr_wav,
                hr_audio_config,
                config,
            )

            add_metrics(train_totals, loss_info)
            train_batches += 1

            if train_batches in train_targets:
                running_metrics = average_metrics(train_totals, train_batches)
                total_loss = float(running_metrics.get("total", loss_info["total"]))
                log_progress(
                    history,
                    "Train",
                    epoch,
                    train_batches,
                    train_total_batches,
                    train_started_at,
                    total_loss,
                    running_metrics,
                    global_step=global_step,
                )

            if max_steps and global_step >= max_steps:
                break

        train_metrics = average_metrics(train_totals, train_batches)
        should_eval = epoch == epochs or (eval_every > 0 and epoch % eval_every == 0)
        val_metrics: dict[str, float | str] = {}
        if should_eval:
            val_metrics = run_validation(model, val_loader, fixed_eval_loader, config, device, hr_audio_config, epoch, history)
            last_val = float(val_metrics.get("total", float("nan")))
            log_event(history, format_eval_summary(epoch, val_metrics), phase="EvalSummary", epoch=epoch, metrics=val_metrics)

        save_checkpoint(
            ckpt_dir / "last.pt",
            model,
            optimizer,
            epoch,
            last_val,
            config,
            global_step=global_step,
            best_val=best_val,
            discriminator=discriminator,
            discriminator_optimizer=discriminator_optimizer,
        )
        if should_eval and math.isfinite(last_val) and last_val < best_val:
            best_val = last_val
            best_path = ckpt_dir / "best.pt"
            save_checkpoint(
                best_path,
                model,
                optimizer,
                epoch,
                last_val,
                config,
                global_step=global_step,
                best_val=best_val,
                discriminator=discriminator,
                discriminator_optimizer=discriminator_optimizer,
            )
            archived_path = copy_to_versioned_results(best_path, "checkpoint.th")
            log_event(history, f"Saved new best checkpoint: {best_path}", checkpoint=best_path, epoch=epoch, val_loss=last_val)
            log_event(history, f"Archived version checkpoint: {archived_path}", checkpoint=archived_path, epoch=epoch)

        row: dict[str, object] = {
            "epoch": epoch,
            "global_step": global_step,
            "train_batches": train_batches,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        append_epoch_log(log_path, row)

        max_steps = config["train"].get("max_train_steps")
        if max_steps and global_step >= max_steps:
            break


if __name__ == "__main__":
    main()
