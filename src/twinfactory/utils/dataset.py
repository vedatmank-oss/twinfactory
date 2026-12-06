"""Load a dataset directory written by M1's write_dataset(), and image path conventions."""
from __future__ import annotations

from pathlib import Path

from twinfactory.schemas import QAItem, SceneSpec, TwinPair
from twinfactory.utils.io import read_jsonl


def image_path_for(images_dir: str | Path, scene_id: str) -> Path:
    """Convention shared with the renderer: <images_dir>/<scene_id>.png (twins: '<id>-tw.png')."""
    return Path(images_dir) / f"{scene_id}.png"


def load_dataset_dir(path: str | Path, items_file: str = "items.jsonl"):
    """Returns (scenes_by_id, items, twin_pairs)."""
    d = Path(path)
    scenes = {s.scene_id: s for s in read_jsonl(d / "scenes.jsonl", SceneSpec)}
    items = read_jsonl(d / items_file, QAItem)
    tw = d / "twins.jsonl"
    pairs = read_jsonl(tw, TwinPair) if tw.exists() else []
    return scenes, items, pairs
