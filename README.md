# MTDDH 小兒骨盆關鍵點偵測

使用預訓練 YOLO11n-Pose 與 YOLO11s-Pose，在每張 X-ray 偵測左右兩側的骨盆與股骨框，再從每個框預測兩個解剖點。資料來自 MTDDH 課程提供的固定分割，原始資料集 DOI 為 10.57760/sciencedb.24372（CC BY 4.0）。

## 執行

在專案根目錄開啟 PowerShell。首次設定用 uv 建立 Python 3.12 環境，並自動選取適合本機的 PyTorch 套件：

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe --torch-backend auto -r requirements.txt
uv pip install --python .venv/Scripts/python.exe "mmengine>=0.6,<1" "mmcv-lite>=2,<3" munkres json-tricks
uv pip install --python .venv/Scripts/python.exe --no-deps mmpose==1.3.2
```

之後直接用專案環境啟動 Notebook；在 VS Code 中也可以選擇同一個 Python 作為 kernel。

```powershell
.\.venv\Scripts\python.exe -m jupyterlab MTDDH.ipynb
```

1. 依序執行 Section 1–3，確認裝置、資料配對、標註與預處理設定。現有 train／val／test 為 1,041／344／347 張，與講義數量不同，直接採用本機資料夾。
2. Section 4 列出四組模型與解析度實驗。Section 5 自動建立資料設定，預設直接載入所選實驗的 `weights/best.pt`。
3. Section 6–10 顯示訓練曲線、Box 與 Pose mAP50–95、各解剖點的原圖像素誤差、個案與跨實驗比較表。重新訓練時，在 Section 1 的 `EXPERIMENTS` 新增實驗名稱及對應的模型與尺寸，選取該名稱，將 `RUN_TRAINING` 設為 `True`。使用相同的 validation split 比較實驗。
4. 現場展示可只執行最後的 Section 11。以 `DEMO_EXPERIMENT` 選擇實驗（預設 B3），載入本機的 `summary_val.csv` 和 `weights/best.pt`，對兩張固定 test 影像推論。左欄是綠色 GT，右欄是紅色預測，標題顯示平均誤差及配對點數。

## 實驗結果

四組在相同的 344 張 validation 影像上比較。訓練上限為 100 epochs，patience 為 20，batch size 為 16，seed 為 37。

| 實驗 | 模型 | 尺寸 | 實際 epochs | PCK@0.05（MMPose）↑ | NME ↓ | 平均誤差 ↓ | Box mAP50–95 ↑ | Pose mAP50–95 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0_baseline | yolo11n-pose.pt | 640 | 87 | 71.66% | 0.04057 | 6.31 px | 0.8255 | 0.9950 |
| A1_resolution960 | yolo11n-pose.pt | 960 | 74 | 67.79% | 0.04382 | 6.79 px | 0.8256 | 0.9950 |
| B2_yolo11s_640 | yolo11s-pose.pt | 640 | 71 | 75.11% | 0.03884 | 6.02 px | 0.8166 | 0.9950 |
| B3_yolo11s_960 | yolo11s-pose.pt | 960 | 91 | 74.40% | 0.03907 | 5.97 px | 0.8224 | 0.9950 |

B2 的 PCK@0.05 最高、NME 最低，因此建議採用 B2 作為最終模型。B3 的平均像素誤差略低，最佳權重來自第 71 輪，於第 91 輪提前停止。在兩張固定 test DEMO 圖上，B3 各配對到 8/8 個點，平均誤差為 2.94 和 5.48 px。

## 指標

Ultralytics 計算 Box 與 Pose mAP50–95。Section 7 以同類別、IoU ≥ 0.5 一對一配對，每個物件保留兩個關鍵點。MMPose 1.3.2 使用原圖預測與 GT 座標、visibility > 0 的 mask，以及 GT 框長邊計算 PCK@0.05 和 NME。比較表另列漏框計錯的 PCK 與配對覆蓋率。每個解剖點的平均像素誤差只納入有標記且成功配對的點。

原始影像、標註、模型權重與訓練輸出需在本機準備。請將課程資料放入 `dataset/{train,val,test}/{images,labels}`。

MMPose 評估也需要 `xtcocotools==1.14.3`。Windows 若無相符的 wheel，請先安裝 Microsoft C++ Build Tools，並在同一個環境執行：

```powershell
uv pip install --python .venv/Scripts/python.exe cython setuptools wheel
uv pip install --python .venv/Scripts/python.exe --no-build-isolation xtcocotools==1.14.3
```
