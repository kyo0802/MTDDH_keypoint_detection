"""Ground-truth loading and metrics (PCK@0.05, NME).

Keypoint order: L_pelvis_lateral, L_pelvis_medial, L_femur_ref, L_femur_head,
R_pelvis_lateral, R_pelvis_medial, R_femur_ref, R_femur_head (L = smaller x).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KEYPOINT_NAMES = [
    "L_pelvis_lateral", "L_pelvis_medial", "L_femur_ref", "L_femur_head",
    "R_pelvis_lateral", "R_pelvis_medial", "R_femur_ref", "R_femur_head",
]
NUM_KPTS = 8
PCK_THRESHOLD = 0.05
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class GroundTruth:
    points: np.ndarray
    vis: np.ndarray
    warnings: list = field(default_factory=list)

    @property
    def norm_dist(self) -> float | None:
        d = float(np.linalg.norm(self.points[1] - self.points[5]))
        return d if d > 1 else None


def read_image_size(path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def load_yolo_gt(label_path: Path, width: int, height: int) -> GroundTruth:
    warnings = []
    rows = []
    for ln, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        vals = [float(v) for v in line.split()]
        if len(vals) != 11:
            raise ValueError(f"{label_path.name} 第 {ln} 行欄位數 {len(vals)}，應為 11")
        coords = [vals[i] for i in (5, 6, 8, 9)]
        if any(c < 0 or c > 1 for c in coords):
            warnings.append(f"第 {ln} 行有座標超出 [0,1]，仍照原值計算")
        rows.append({
            "cls": int(vals[0]),
            "cx": vals[1] * width,
            "kpts": np.array([[vals[5] * width, vals[6] * height],
                              [vals[8] * width, vals[9] * height]], dtype=float),
            "vis": np.array([vals[7], vals[10]], dtype=float),
        })
    points = np.full((NUM_KPTS, 2), np.nan)
    vis = np.zeros(NUM_KPTS)
    for cls_id, offset in ((0, 0), (1, 2)):
        objs = sorted((r for r in rows if r["cls"] == cls_id), key=lambda r: r["cx"])
        if len(objs) != 2:
            raise ValueError(f"{label_path.name} 類別 {cls_id} 有 {len(objs)} 個物件，應為 2")
        for side, obj in enumerate(objs):
            base = side * 4 + offset
            points[base:base + 2] = obj["kpts"]
            vis[base:base + 2] = obj["vis"]
    return GroundTruth(points, vis, warnings)


def find_label_dir(folder: Path) -> Path | None:
    for cand in (folder / "labels", folder.parent / "labels", folder):
        if cand.is_dir() and any(cand.glob("*.txt")):
            return cand
    return None


def find_image_dir(folder: Path) -> Path:
    sub = folder / "images"
    return sub if sub.is_dir() else folder


def list_images(image_dir: Path) -> list[Path]:
    return sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def normalize_prediction(raw) -> tuple[list, list]:
    kpts = raw.get("keypoints") if isinstance(raw, dict) else raw
    scores = raw.get("scores") if isinstance(raw, dict) else None
    if kpts is None or len(kpts) != NUM_KPTS:
        raise ValueError(f"需要 {NUM_KPTS} 個點，收到 {None if kpts is None else len(kpts)} 個")
    out = []
    for i, p in enumerate(kpts):
        if p is None:
            out.append(None)
            continue
        if len(p) < 2:
            raise ValueError(f"第 {i} 點格式錯誤：{p!r}")
        x, y = float(p[0]), float(p[1])
        out.append(None if (math.isnan(x) or math.isnan(y)) else [x, y])
    if scores is not None and len(scores) != NUM_KPTS:
        scores = None
    return out, scores


@dataclass
class ImageScore:
    errors_px: list
    errors_norm: list
    counted: list
    correct: int
    total: int
    missing: int
    nme: float | None
    pck: float | None
    norm_dist: float | None
    notes: list


def score_image(pred: list, gt: GroundTruth) -> ImageScore:
    d = gt.norm_dist
    notes = list(gt.warnings)
    errors_px, errors_norm, counted = [], [], []
    correct = total = missing = 0
    norm_errs = []
    for i in range(NUM_KPTS):
        v = gt.vis[i]
        use = v > 0 and not np.isnan(gt.points[i]).any()
        counted.append(bool(use))
        if not use:
            errors_px.append(None); errors_norm.append(None)
            continue
        total += 1
        if pred[i] is None or d is None:
            missing += pred[i] is None
            errors_px.append(None); errors_norm.append(None)
            continue
        e = float(np.linalg.norm(np.asarray(pred[i]) - gt.points[i]))
        en = e / d
        errors_px.append(e); errors_norm.append(en)
        norm_errs.append(en)
        if en <= PCK_THRESHOLD:
            correct += 1
    if d is None:
        notes.append("GT 左右三叉軟骨距離過小，無法正規化")
    if d is not None and all(p is not None for p in pred):
        p = np.asarray(pred)
        swapped = np.concatenate([p[4:], p[:4]])
        e1 = np.linalg.norm(p - gt.points, axis=1).mean()
        e2 = np.linalg.norm(swapped - gt.points, axis=1).mean()
        if e2 < 0.5 * e1 and e1 / d > PCK_THRESHOLD:
            notes.append("左右 4 點疑似顛倒（image_left 應為 x 較小的一側）")
    return ImageScore(
        errors_px, errors_norm, counted, correct, total, missing,
        float(np.mean(norm_errs)) if norm_errs else None,
        correct / total if total else None, d, notes,
    )


def summarize(scores: list[ImageScore]) -> dict:
    all_norm = [e for s in scores for e in s.errors_norm if e is not None]
    total = sum(s.total for s in scores)
    correct = sum(s.correct for s in scores)
    missing = sum(s.missing for s in scores)
    per_kpt = []
    for k in range(NUM_KPTS):
        errs = [s.errors_norm[k] for s in scores if s.counted[k]]
        n = len(errs)
        ok = sum(1 for e in errs if e is not None and e <= PCK_THRESHOLD)
        valid = [e for e in errs if e is not None]
        per_kpt.append({
            "name": KEYPOINT_NAMES[k],
            "pck": ok / n if n else None,
            "nme": float(np.mean(valid)) if valid else None,
            "n": n,
        })
    return {
        "images": len(scores),
        "total_keypoints": total,
        "correct_keypoints": correct,
        "missing_keypoints": missing,
        "pck_at_0_05": correct / total if total else None,
        "nme": float(np.mean(all_norm)) if all_norm else None,
        "missing_rate": missing / total if total else None,
        "per_keypoint": per_kpt,
    }
