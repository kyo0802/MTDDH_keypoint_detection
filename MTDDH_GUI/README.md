# MTDDH Demo GUI（G9 YOLO26m-Pose）

```
MTDDH_GUI/
├─ mtddh_grader.py        GUI 入口（課程提供，未修改）
├─ grader/                評分程式（課程提供，未修改）
├─ my_prediction.py       只填了 predict() 的「預測程式」區塊
├─ g9_model.py            G9 推論：704 px＋水平翻轉平均（同 MTDDH.ipynb 第 5 節）
├─ weights/
│  └─ g9_yolo26m_selected.pt   = outputs/G9_yolo26m_standard/weights/selected.pt
└─ requirements.txt       課程版本＋ultralytics、scipy
```

## 環境（uv）

本機可以直接用專案根目錄的 `.venv`（已含所有套件）：

```powershell
..\.venv\Scripts\python.exe mtddh_grader.py
```

在另一台筆電從頭建立（於 `MTDDH_GUI` 資料夾內執行；`--torch-backend auto` 會依顯卡選 CUDA 或 CPU 版 PyTorch）：

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe --torch-backend auto -r requirements.txt
.venv\Scripts\python.exe mtddh_grader.py
```

## 評分

開啟 GUI 後選擇資料夾（例如 `..\dataset\test`，裡面有 `images/`、`labels/`），按「開始評分」。
GUI 會自動使用 GPU，沒有 GPU 時改用 CPU。

347 張 test 的結果（以 grader 本身的程式計算）：PCK@0.05 **98.88%**、NME **0.01385**、無漏點；
GPU 約 0.3 秒/張，CPU 約 0.5 秒/張。
GUI 的 NME/PCK 以左右三叉軟骨距離正規化，和 Notebook 用 GT 框長邊的 87.01% 不是同一個尺度。
