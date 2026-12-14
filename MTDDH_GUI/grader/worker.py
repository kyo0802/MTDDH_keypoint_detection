"""Prediction subprocess: imports my_prediction.py and streams results as JSONL."""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
NUM_KPTS = 8


class Proto:
    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8")

    def emit(self, **obj):
        self.f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.f.flush()
        try:
            os.fsync(self.f.fileno())
        except OSError:
            pass


def detect_submission(folder: Path) -> dict:
    script = Path(folder) / "my_prediction.py"
    if script.is_file():
        return {"mode": "my_prediction.py", "script": str(script)}
    return {"mode": None, "script": None, "message": "找不到 my_prediction.py"}


def read_image_bgr(path: Path):
    import cv2
    import numpy as np
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"無法讀取影像 {path.name}")
    return img


def _tolist(v):
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return v.tolist() if hasattr(v, "tolist") else v


def objects_to_points(objs, img_w):
    pts, scores = [None] * NUM_KPTS, [0.0] * NUM_KPTS
    norm = []
    for o in objs:
        kp = [list(map(float, _tolist(k)[:2])) for k in _tolist(o["keypoints"])[:2]]
        if len(kp) != 2:
            raise ValueError("每個物件的 keypoints 需要 2 個點")
        norm.append({"cls": int(_tolist(o["cls"])), "kp": kp,
                     "conf": float(_tolist(o.get("conf", 1.0))),
                     "x": (kp[0][0] + kp[1][0]) / 2})
    for cls_id, offset in ((0, 0), (1, 2)):
        cand = sorted((o for o in norm if o["cls"] == cls_id), key=lambda o: -o["conf"])[:2]
        if len(cand) == 2:
            sides = list(zip(sorted(cand, key=lambda o: o["x"]), (0, 1)))
        elif len(cand) == 1:
            sides = [(cand[0], 0 if cand[0]["x"] < img_w / 2 else 1)]
        else:
            sides = []
        for o, side in sides:
            for k in range(2):
                pts[side * 4 + offset + k] = o["kp"][k]
                scores[side * 4 + offset + k] = o["conf"]
    return pts, scores


def validate_objects(out, img_w):
    if hasattr(out, "keypoints") and hasattr(out, "boxes"):
        raise ValueError("predict() 回傳的是 YOLO 推論結果，請照範本轉成 objects list 再 return")
    if not isinstance(out, (list, tuple)):
        raise ValueError(f"predict() 必須回傳 list（objects），收到 {type(out).__name__}")
    for i, o in enumerate(out):
        if not isinstance(o, dict) or "cls" not in o or "keypoints" not in o:
            raise ValueError(f"objects[{i}] 必須是 {{'cls': 0或1, 'keypoints': [[x0, y0], [x1, y1]], 'conf': 信心}}")
        c = int(_tolist(o["cls"]))
        if c not in (0, 1):
            raise ValueError(f"objects[{i}] 的 cls 必須是 0（hip_pelvis）或 1（hip_femour），收到 {c}")
        kp = _tolist(o["keypoints"])
        if len(kp) != 2 or any(len(_tolist(k)) < 2 for k in kp):
            raise ValueError(f"objects[{i}] 的 keypoints 必須是 2 個點 [[x0, y0], [x1, y1]]")
    return objects_to_points(out, img_w)


class PredictFnAdapter:

    def __init__(self, script: str, device: str):
        folder = str(Path(script).parent)
        os.environ["MTDDH_DEVICE"] = device
        for p in (folder, str(Path(__file__).resolve().parents[1])):
            if p not in sys.path:
                sys.path.insert(0, p)
        os.chdir(folder)
        spec = importlib.util.spec_from_file_location("my_prediction", script)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["my_prediction"] = mod
        spec.loader.exec_module(mod)
        if not callable(getattr(mod, "predict", None)):
            raise AttributeError("my_prediction.py 裡找不到 predict() 函式")
        n = len(inspect.signature(mod.predict).parameters)
        self.fn = mod.predict
        self.nargs = n

    def predict(self, image, path):
        out = self.fn(str(path), image) if self.nargs >= 2 else self.fn(str(path))
        return validate_objects(out, image.shape[1])


def resolve_device(req: str) -> str:
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except Exception:
        has_cuda = False
    if req == "auto":
        return "cuda" if has_cuda else "cpu"
    if req.startswith("cuda") and not has_cuda:
        return "cpu"
    return req


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--proto", required=True)
    ap.add_argument("--log", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    proto = Proto(Path(args.proto))
    if args.log:
        logf = open(args.log, "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = logf
    try:
        sub = detect_submission(Path(args.submission))
        if sub["mode"] is None:
            raise FileNotFoundError(sub.get("message", "找不到 my_prediction.py"))
        device = resolve_device(args.device)
    except Exception as e:
        proto.emit(type="fatal", stage="setup", message=str(e), traceback=traceback.format_exc())
        return 2

    t0 = time.perf_counter()
    try:
        adapter = PredictFnAdapter(sub["script"], device)
    except BaseException as e:
        proto.emit(type="fatal", stage="load", message=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        return 3
    proto.emit(type="loaded", mode=sub["mode"], device=device,
               seconds=round(time.perf_counter() - t0, 3))

    images = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    for path in images:
        proto.emit(type="start", image=path.name)
        t = time.perf_counter()
        try:
            img = read_image_bgr(path)
            pts, scores = adapter.predict(img, path)
            proto.emit(type="pred", image=path.name, keypoints=pts, scores=scores,
                       seconds=round(time.perf_counter() - t, 4))
        except BaseException as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            print(traceback.format_exc(), file=sys.stderr)
            proto.emit(type="error", image=path.name, message=f"{type(e).__name__}: {e}",
                       traceback=traceback.format_exc())
    proto.emit(type="done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
