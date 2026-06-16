from __future__ import annotations

import argparse
import sys

import torch

from aero.dataset import BWEDataset
from aero.model import build_model
from aero.utils import get_device, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare full-clip AERO output with frame-by-frame output.")
    parser.add_argument("--config", default="configs/main_config.yaml", help="Path to the YAML config.")
    parser.add_argument("--checkpoint", default="", help="Optional causal checkpoint path.")
    parser.add_argument("--split", choices=["train", "val"], default="val", help="Dataset split to sample from.")
    parser.add_argument("--index", type=int, default=0, help="Clip index inside the selected split.")
    parser.add_argument("--max-frames", type=int, default=0, help="Use 0 for the full clip, or a smaller debug length.")
    parser.add_argument("--atol", type=float, default=1e-4, help="Maximum allowed absolute error.")
    parser.add_argument("--seed", type=int, default=0, help="Seed used when no checkpoint is given.")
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
    torch.manual_seed(args.seed)  # Make dataset/model choices repeatable.
    device = get_device(config["device"])  # Use the configured device.
    dataset = make_dataset(config, args.split)  # Build the selected dataset split.
    item = dataset[args.index]  # Load one real clip.
    lr_spec = item["lr_spec"].unsqueeze(0).to(device)  # Add batch dim: [1, 2, F, T].
    if args.max_frames > 0:  # Optional speed limit for quick debugging.
        lr_spec = lr_spec[..., : args.max_frames]  # Keep the first N frames of the same clip.
    model = load_model(config, args.checkpoint, device, args.seed)  # Build or load the model.
    model.eval()  # Disable training-only behavior.
    with torch.no_grad():  # Verification does not need gradients.
        pred_full = model(lr_spec)  # Run full-clip inference.
        pred_stream = model.forward_stream(lr_spec)  # Run frame-by-frame inference.
    error = (pred_full - pred_stream).abs().max().item()  # Measure worst absolute difference.
    print(f"clip_key={item['key']}")  # Report which clip was used.
    print(f"frames={lr_spec.shape[-1]}")  # Report how many frames were compared.
    print(f"pred_full_shape={tuple(pred_full.shape)}")  # Report full output shape.
    print(f"pred_stream_shape={tuple(pred_stream.shape)}")  # Report streamed output shape.
    print(f"max_abs_error={error:.10g}")  # Report numerical difference.
    print(f"threshold={args.atol:.10g}")  # Report pass threshold.
    if error > args.atol:  # Fail if the stream path diverges too much.
        raise SystemExit(1)  # Non-zero exit code marks validation failure.
    raise SystemExit(0)  # Zero exit code marks validation success.


if __name__ == "__main__":
    main()
