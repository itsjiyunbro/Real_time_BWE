from __future__ import annotations

import random
import shutil
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from aero import __version__


KST = timezone(timedelta(hours=9), name="KST")


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:  # Read YAML as UTF-8.
        return yaml.safe_load(f)  # Return config as a Python dictionary.


def set_seed(seed: int) -> None:
    random.seed(seed)  # Fix Python RNG.
    np.random.seed(seed)  # Fix NumPy RNG.
    torch.manual_seed(seed)  # Fix PyTorch CPU RNG.
    if torch.cuda.is_available():  # Fix CUDA RNG when available.
        torch.cuda.manual_seed_all(seed)


def get_device(name: str) -> torch.device:
    if name == "auto":  # Select CUDA automatically when available.
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)  # Use the explicit config value.


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)  # Normalize path-like input.
    path.mkdir(parents=True, exist_ok=True)  # Create missing parents.
    return path  # Return normalized path.


def current_time() -> str:
    return datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S")  # Return KST timestamp.


def log_with_time(message: str) -> None:
    print(f"[{current_time()}] - {message}", flush=True)  # Print timestamped progress.


def versioned_results_dir() -> Path:
    return ensure_dir(Path("results") / f"v{__version__}")  # Use results/v<framework_version>.


def copy_to_versioned_results(source: str | Path, filename: str | None = None) -> Path:
    source = Path(source)  # Normalize source path.
    target = versioned_results_dir() / (filename or source.name)  # Build versioned target path.
    target.parent.mkdir(parents=True, exist_ok=True)  # Ensure target parent exists.
    shutil.copy2(source, target)  # Preserve metadata while copying.
    return target  # Return copied target path.


def remove_tree(path: str | Path) -> None:
    path = Path(path)
    if not path.exists():
        return

    def clear_readonly_and_retry(func, target: str, _exc_info) -> None:
        target_path = Path(target)
        try:
            target_path.chmod(target_path.stat().st_mode | stat.S_IWRITE)
        except OSError:
            pass
        func(target)

    shutil.rmtree(path, onerror=clear_readonly_and_retry)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    config: dict,
    global_step: int | None = None,
    best_val: float | None = None,
    discriminator: torch.nn.Module | None = None,
    discriminator_optimizer: torch.optim.Optimizer | None = None,
) -> None:
    path = Path(path)  # Normalize checkpoint path.
    path.parent.mkdir(parents=True, exist_ok=True)  # Ensure checkpoint directory exists.
    checkpoint = {  # Store generator state and experiment metadata.
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_loss": val_loss,
        "config": config,
        "framework_version": __version__,
    }
    if global_step is not None:  # Store progress for resume logs and max-step debug runs.
        checkpoint["global_step"] = global_step
    if best_val is not None:  # Store the best validation loss known at save time.
        checkpoint["best_val"] = best_val
    if discriminator is not None:  # Store MSD state for adversarial runs.
        checkpoint["discriminator_state_dict"] = discriminator.state_dict()
    if discriminator_optimizer is not None:  # Store MSD optimizer state.
        checkpoint["discriminator_optimizer_state_dict"] = discriminator_optimizer.state_dict()
    torch.save(checkpoint, path)  # Write checkpoint file.
