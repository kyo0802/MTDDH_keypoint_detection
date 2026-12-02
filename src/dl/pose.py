import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.optimize import linear_sum_assignment
import torch
from torchvision.ops import box_iou

point_names = {0: ("ASM", "TCC"), 1: ("FHC", "MOFM")}


def read_labels(path):
    rows = np.loadtxt(path, ndmin=2)
    if rows.size == 0:
        return np.empty((0, 11))
    if rows.shape[1] != 11:
        raise ValueError(f"{path}: expected 11 columns")
    coords = rows[:, [1, 2, 3, 4, 5, 6, 8, 9]]
    if not (np.isin(rows[:, 0], [0, 1]).all()
            and ((0 <= coords) & (coords <= 1)).all()
            and (rows[:, 3:5] > 0).all()
            and np.isin(rows[:, [7, 10]], [0, 1, 2]).all()):
        raise ValueError(f"Invalid annotation: {path}")
    return rows


def ground_truth(path):
    with Image.open(path) as img:
        size = np.array(img.size)
    rows = read_labels(path.parent.parent / "labels" / (path.stem + ".txt"))
    center = rows[:, 1:3] * size
    half = rows[:, 3:5] * size / 2
    boxes = np.column_stack([center - half, center + half])
    points = rows[:, 5:].reshape(-1, 2, 3).copy()
    points[:, :, :2] *= size
    return boxes, rows[:, 0].astype(int), points


def draw_objects(ax, boxes, classes, points, color):
    for box, cls, pair in zip(boxes, classes, points):
        x, y, right, bottom = box
        ax.add_patch(Rectangle((x,y), right-x, bottom-y, fill=False, edgecolor=color))
        for name, (px, py, valid) in zip(point_names[cls], pair):
            if valid > 0:
                ax.scatter(px, py, color=color, s=16)
                ax.text(px, py, name, color=color, fontsize=7)
    ax.axis("off")


def match_boxes(gt_boxes, gt_classes, pred_boxes, pred_classes, min_iou=0.5):
    matches = {}
    for cls in point_names:
        gt_indices = np.flatnonzero(gt_classes == cls)
        pred_indices = np.flatnonzero(pred_classes == cls)
        if not len(gt_indices) or not len(pred_indices):
            continue
        iou = box_iou(torch.tensor(gt_boxes[gt_indices]), torch.tensor(pred_boxes[pred_indices])).numpy()
        valid = iou >= min_iou
        score = np.where(valid, min(iou.shape) + 1 + iou, 0)
        rows, cols = linear_sum_assignment(-score)
        for i, j in zip(rows, cols):
            if valid[i, j]:
                matches[gt_indices[i]] = pred_indices[j]
    return matches


def unpack(result):
    result = result.cpu()
    return result.boxes.xyxy.numpy(), result.boxes.cls.numpy().astype(int), result.keypoints.xy.numpy()


def point_errors(gt, pred, min_iou=0.5):
    boxes, classes, points = gt
    pred_boxes, pred_classes, xy = pred
    matches = match_boxes(boxes, classes, pred_boxes, pred_classes, min_iou)
    rows = []
    for i, box in enumerate(boxes):
        scale = max(box[2:] - box[:2])
        for k, (x, y, visibility) in enumerate(points[i]):
            if visibility == 0:
                continue
            px, py = xy[matches[i], k] if i in matches else (np.nan, np.nan)
            distance = np.hypot(px - x, py - y)
            rows.append(dict(point=point_names[classes[i]][k], matched=i in matches,
                             x=x, y=y, px=px, py=py, scale=scale, error_px=distance,
                             error=distance / scale))
    return rows, matches


def draw_prediction(ax, pred):
    boxes, classes, xy = pred
    points = np.concatenate([xy, np.ones((*xy.shape[:2], 1))], axis=2)
    draw_objects(ax, boxes, classes, points, "red")
