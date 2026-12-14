"""G9 YOLO26m-Pose 推論（與 MTDDH.ipynb 第 5 節 predict() 相同流程）。

704 px 推論，原圖與水平翻轉圖各跑一次；翻轉結果翻回原座標後，
以同類別、IoU >= 0.5 的匈牙利配對把關鍵點取平均，框與信心值沿用原圖結果。
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou

WEIGHTS = Path(__file__).resolve().parent / "weights" / "g9_yolo26m_selected.pt"
INFER_SIZE = 704
FLIP_KEEP_CONF = 0.15   # 翻轉圖只保留此信心以上的框參與平均
CONFIDENCE = 0.25       # 輸出給 GUI 的框門檻（與 Notebook 評估相同）
MATCH_IOU = 0.5


def to_ultralytics_device(device: str):
    """grader 給 'cpu' / 'cuda' / 'cuda:N'，Ultralytics 要 'cpu' 或 GPU 編號。"""
    device = str(device)
    if device.startswith("cuda"):
        return int(device.split(":")[1]) if ":" in device else 0
    return device


def load_model(weights=WEIGHTS):
    from ultralytics import YOLO
    if not Path(weights).is_file():
        raise FileNotFoundError(f"找不到權重檔：{weights}")
    return YOLO(str(weights))


def match_boxes(gt_boxes, gt_classes, pred_boxes, pred_classes, min_iou=0.5):
    matches = {}
    for cls in (0, 1):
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


def infer(model, image, device="cpu", size=INFER_SIZE, flip_test=True):
    """image: BGR numpy (H, W, 3)。回傳原圖像素座標的 boxes、classes、scores、keypoints (N, 2, 2)。"""
    dev = to_ultralytics_device(device)
    result = model.predict(image, imgsz=size, device=dev, conf=0.001, verbose=False)[0].cpu()
    boxes = result.boxes.xyxy.numpy()
    classes = result.boxes.cls.numpy().astype(int)
    scores = result.boxes.conf.numpy()
    xy = result.keypoints.xy.numpy().copy()
    if flip_test and len(boxes):
        other = model.predict(cv2.flip(image, 1), imgsz=size, device=dev, conf=0.001, verbose=False)[0].cpu()
        keep = other.boxes.conf.numpy() >= FLIP_KEEP_CONF
        width = image.shape[1]
        f_boxes = other.boxes.xyxy.numpy()[keep].copy()
        f_boxes[:, [0, 2]] = width - f_boxes[:, [2, 0]]
        f_points = other.keypoints.xy.numpy()[keep].copy()
        f_points[..., 0] = width - 1 - f_points[..., 0]
        matches = match_boxes(boxes, classes, f_boxes, other.boxes.cls.numpy()[keep].astype(int), MATCH_IOU)
        for a, b in matches.items():
            xy[a] = (xy[a] + f_points[b]) / 2
    return boxes, classes, scores, xy
