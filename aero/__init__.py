"""Small, readable AERO-style bandwidth extension framework."""

from pathlib import Path


# Keep runtime result/checkpoint metadata synchronized with the project VERSION.
__version__ = (Path(__file__).resolve().parents[1] / "VERSION").read_text(encoding="utf-8").strip()
