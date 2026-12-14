"""
=====================================================================
只需要修改這個檔案裡 predict() 的內容，其他檔案都不需要修改。
=====================================================================
GUI 會對測試資料夾裡的每一張影像呼叫一次 predict()。

輸入
  image_path : 影像檔路徑（字串），可以直接丟給模型或 cv2.imread
  image      : 同一張影像已讀好的 numpy 陣列，形狀 (高, 寬, 3)，BGR 色彩
               （兩個擇一使用即可）

輸出：objects（結構和標註檔相同）
  把模型找到的每一個物件加進 objects，每個物件的格式是：
      {"cls": 類別, "keypoints": [[x0, y0], [x1, y1]], "conf": 信心值}

      cls 0 = hip_pelvis ：kpt0 髖臼外緣、       kpt1 三叉軟骨中心
      cls 1 = hip_femour ：kpt0 股骨近端參考點、  kpt1 股骨頭中心
=====================================================================
"""
from grader import load_once, DEVICE
def predict(image_path, image):
  """ objects 範例
  objects = [
    {"cls": 0, "keypoints": [[x0, y0], [x1, y1]], "conf": 0.95},
    {"cls": 0, "keypoints": [[x0, y0], [x1, y1]], "conf": 0.93},
    {"cls": 1, "keypoints": [[x0, y0], [x1, y1]], "conf": 0.90},
    {"cls": 1, "keypoints": [[x0, y0], [x1, y1]], "conf": 0.88},
  ]
  """
  objects = []
  # ======================== 預測程式：開始 ========================
  # G9 YOLO26m-Pose：權重在 weights/，推論流程在旁邊的 g9_model.py
  import g9_model

  model = load_once(g9_model.load_model)
  boxes, classes, scores, xy = g9_model.infer(model, image, DEVICE)
  for cls, conf, pair in zip(classes, scores, xy):
    if conf < g9_model.CONFIDENCE:
      continue
    objects.append({
      "cls": int(cls),
      "keypoints": [[float(x), float(y)] for x, y in pair],
      "conf": float(conf),
    })
  # ======================== 預測程式：結束 ========================

  return objects# 固定，不要修改
