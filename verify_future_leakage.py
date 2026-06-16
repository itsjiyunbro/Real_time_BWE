from __future__ import annotations

import argparse

import torch

from aero.dataset import BWEDataset
from aero.model import build_model
from aero.utils import get_device, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check whether future input frames change past AERO outputs.")
    parser.add_argument("--config", default="configs/main_config.yaml", help="Path to the YAML config.")
    parser.add_argument("--checkpoint", default="", help="Optional causal checkpoint path.")
    parser.add_argument("--split", choices=["train", "val"], default="val", help="Dataset split to sample from.")
    parser.add_argument("--index", type=int, default=0, help="Clip index inside the selected split.")
    parser.add_argument("--cutoff", type=int, default=50, help="Frames before this index must stay unchanged.")
    parser.add_argument("--max-frames", type=int, default=0, help="Use 0 for the full clip, or a smaller debug length.")
    parser.add_argument("--atol", type=float, default=1e-4, help="Maximum allowed past-frame error.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for random model init and future replacement.")
    return parser.parse_args()


def make_dataset(config: dict, split: str) -> BWEDataset:
    data_cfg = config["data"]  # Read data-related config values.
    split_name = data_cfg["train_split"] if split == "train" else data_cfg["val_split"]  # Pick train or val split.
    return BWEDataset(
        egs_dir=data_cfg["egs_dir"],  # Directory containing prepared examples.
        split=split_name,  # Dataset split name used by the manifests.
        lr_json=data_cfg["lr_json"],  # Low-resolution manifest path.
        hr_json=data_cfg["hr_json"],  # High-resolution manifest path.
        lr_sample_rate=data_cfg["lr_sample_rate"],  # Low-resolution sample rate.
        hr_sample_rate=data_cfg["hr_sample_rate"],  # High-resolution sample rate.
        segment_seconds=data_cfg["segment_seconds"],  # Clip length used during training.
        audio_config=config["audio"],  # STFT config, including center=False.
    )


def load_model(config: dict, checkpoint_path: str, device: torch.device, seed: int) -> torch.nn.Module:
    if checkpoint_path:  # A checkpoint fixes the exact trained weights.
        checkpoint = torch.load(checkpoint_path, map_location=device)  # Load weights onto the selected device.
        checkpoint_config = checkpoint.get("config", config)  # Prefer the config saved with the checkpoint.
        config["model"] = checkpoint_config.get("model", config["model"])  # Restore matching model structure.
        model = build_model(config["model"]).to(device)  # Build the causal model.
        model.load_state_dict(checkpoint["model_state_dict"])  # Load trained parameters.
        return model  # Return checkpoint-backed model.
    torch.manual_seed(seed)  # Make random-weight verification repeatable.
    return build_model(config["model"]).to(device)  # Return a fresh causal model.


def main() -> None:
    args = parse_args()  # Parse command line arguments.
    config = load_config(args.config)  # Load YAML config.
    torch.manual_seed(args.seed)  # Make random future replacement repeatable.
    device = get_device(config["device"])  # Use the configured device.
    dataset = make_dataset(config, args.split)  # Build the selected dataset split.
    item = dataset[args.index]  # Load one real clip.
    lr_spec = item["lr_spec"].unsqueeze(0).to(device)  # Add batch dim: [1, 2, F, T].
    if args.max_frames > 0:  # Optional speed limit for quick debugging.
        lr_spec = lr_spec[..., : args.max_frames]  # Keep the first N frames of the same clip.
    if not 0 < args.cutoff < lr_spec.shape[-1]:  # The cutoff must leave both past and future regions.
        raise ValueError(f"cutoff must be between 1 and {lr_spec.shape[-1] - 1}, got {args.cutoff}")
    changed = lr_spec.clone()  # Copy the original input clip.
    changed[..., args.cutoff :] = torch.randn_like(changed[..., args.cutoff :])  # Replace only future frames.
    model = load_model(config, args.checkpoint, device, args.seed)  # Build or load the model.
    model.eval()  # Disable training-only behavior.
    with torch.no_grad():  # Verification does not need gradients.
        pred_original = model(lr_spec)  # Run inference on the original full clip.
        pred_changed = model(changed)  # Run inference after changing only future frames.
    past_error = (pred_original[..., : args.cutoff] - pred_changed[..., : args.cutoff]).abs().max().item()  # Past diff.
    future_error = (pred_original[..., args.cutoff :] - pred_changed[..., args.cutoff :]).abs().mean().item()  # Sanity diff.
    print(f"clip_key={item['key']}")  # Report which clip was used.
    print(f"frames={lr_spec.shape[-1]}")  # Report total compared frames.
    print(f"cutoff={args.cutoff}")  # Report the first changed frame index.
    print(f"past_max_abs_error={past_error:.10g}")  # Report whether past outputs changed.
    print(f"future_mean_abs_error={future_error:.10g}")  # Report that changed future inputs affected future outputs.
    print(f"threshold={args.atol:.10g}")  # Report pass threshold.
    if past_error > args.atol:  # Future leakage is present if past output changed too much.
        raise SystemExit(1)  # Non-zero exit code marks validation failure.
    raise SystemExit(0)  # Zero exit code marks validation success.


if __name__ == "__main__":
    main()
