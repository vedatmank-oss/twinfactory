"""Evidence-sufficiency checks (Task 4).

Structural gate (no model, per item): the evidence boxes the renderer produced must be complete,
inside the image, and actually sit on drawn content. This catches bounding-box bugs such as a
flipped y axis. It also exposes mask_image(), which paints the boxes out.

Model-based check (per task type): a model shown the MASKED image should not beat the
majority-class baseline; if it does, the answer is recoverable from outside the evidence region.
Evidence box convention (schemas.edge_ref): node box ref = node id, edge box ref = 'u-v'.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from twinfactory.schemas import EvidenceBox, QAItem, SceneSpec
from twinfactory.validate.balance import majority_baselines
from twinfactory.validate.common import GateResult, binom_sf

GATE = "evidence_ablation"


def background_color(arr: np.ndarray) -> np.ndarray:
    ring = np.concatenate([arr[:3].reshape(-1, 3), arr[-3:].reshape(-1, 3),
                           arr[:, :3].reshape(-1, 3), arr[:, -3:].reshape(-1, 3)])
    return np.median(ring, axis=0)


def _rect(b: EvidenceBox, w: int, h: int, pad: int = 0) -> tuple[int, int, int, int]:
    return (max(0, int(np.floor(b.x)) - pad), max(0, int(np.floor(b.y)) - pad),
            min(w, int(np.ceil(b.x + b.w)) + pad), min(h, int(np.ceil(b.y + b.h)) + pad))


def mask_image(img: Image.Image, boxes: Iterable[EvidenceBox], pad: int = 2) -> Image.Image:
    """Return a copy with every evidence box painted in the background colour."""
    rgb = img.convert("RGB")
    arr = np.array(rgb)
    fill = background_color(arr)
    h, w = arr.shape[:2]
    for b in boxes:
        x0, y0, x1, y1 = _rect(b, w, h, pad)
        if x1 > x0 and y1 > y0:
            arr[y0:y1, x0:x1] = fill
    return Image.fromarray(arr)


def _missing_refs(item: QAItem) -> list[str]:
    have = {b.ref for b in item.evidence_boxes}
    miss = [n for n in item.evidence.nodes if n not in have]
    for u, v in item.evidence.edges:
        if f"{u}-{v}" not in have and f"{v}-{u}" not in have:
            miss.append(f"{u}-{v}")
    return miss


def check_item(item: QAItem, spec: SceneSpec, image_path: str | Path | None, *,
               min_ink: float = 0.002, max_area_frac: float = 0.9, local_refs: int = 6,
               tolerance: int = 24) -> GateResult:
    n_refs = len(item.evidence.nodes) + len(item.evidence.edges)
    if n_refs == 0:
        return GateResult.fail(GATE, "item has no evidence refs")
    if image_path is None or not Path(image_path).exists():
        return GateResult.fail(GATE, "image not found")
    miss = _missing_refs(item)
    if miss:
        return GateResult.fail(GATE, f"evidence boxes missing for {len(miss)} refs (e.g. {miss[0]})")

    img = Image.open(image_path).convert("RGB")
    arr = np.array(img)
    H, W = arr.shape[:2]
    bg = background_color(arr)
    ink = np.abs(arr.astype(int) - bg.astype(int)).max(axis=2) > tolerance
    covered = np.zeros((H, W), dtype=bool)
    for b in item.evidence_boxes:
        if b.w <= 0 or b.h <= 0:
            return GateResult.fail(GATE, f"box {b.ref} has no area")
        inside = max(0.0, min(W, b.x + b.w) - max(0.0, b.x)) * max(0.0, min(H, b.y + b.h) - max(0.0, b.y))
        if inside < 0.9 * b.w * b.h:
            return GateResult.fail(GATE, f"box {b.ref} lies outside the image")
        x0, y0, x1, y1 = _rect(b, W, H, pad=2)
        region = ink[y0:y1, x0:x1]
        if region.size == 0 or region.mean() < min_ink:
            return GateResult.fail(GATE, f"box {b.ref} contains no drawn content (misplaced box?)")
        covered[y0:y1, x0:x1] = True

    frac = float(covered.mean())
    if n_refs <= local_refs and frac > max_area_frac:
        return GateResult.fail(GATE, f"evidence boxes cover {frac:.0%} of the image: masking hides everything")
    masked = np.array(mask_image(img, item.evidence_boxes))
    if np.array_equal(masked, arr):
        return GateResult.fail(GATE, "masking the evidence does not change the image")
    return GateResult.ok(GATE, covered_fraction=round(frac, 3))


@dataclass
class AblationReport:
    per_task: dict[str, dict] = field(default_factory=dict)
    flagged_tasks: list[str] = field(default_factory=list)


def write_masked_images(items: Iterable[QAItem], images_dir: str | Path, out_dir: str | Path) -> dict[str, Path]:
    """One masked PNG per item that has boxes: <out_dir>/<item_id>.png. Returns item_id -> path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for it in items:
        src = Path(images_dir) / f"{it.scene_id}.png"
        if not it.evidence_boxes or not src.exists():
            continue
        p = out / f"{it.item_id}.png"
        mask_image(Image.open(src), it.evidence_boxes).save(p)
        paths[it.item_id] = p
    return paths


def analyze_masked_results(items: list[QAItem], correct_by_item: dict[str, bool], *, alpha: float = 0.01,
                           margin: float = 0.10, min_n: int = 20) -> AblationReport:
    """Per task type: is accuracy on MASKED images above the majority-class baseline?
    `correct_by_item` comes from running a model on write_masked_images() output."""
    base = majority_baselines(items)
    by: dict[str, list[bool]] = collections.defaultdict(list)
    for it in items:
        if it.item_id in correct_by_item:
            by[it.task_type].append(correct_by_item[it.item_id])
    rep = AblationReport()
    for task, vals in sorted(by.items()):
        n, k = len(vals), sum(vals)
        row = {"n": n, "masked_accuracy": round(k / n, 3), "chance": round(base[task], 3),
               "p_value": binom_sf(k, n, base[task])}
        row["flagged"] = n >= min_n and row["p_value"] < alpha and k / n - base[task] >= margin
        rep.per_task[task] = row
        if row["flagged"]:
            rep.flagged_tasks.append(task)
    return rep
