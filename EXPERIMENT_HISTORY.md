# 歷次實驗紀錄

以下保留當時的結果、設定與操作紀錄。舊指令對應整理前的程式版本，目前的執行入口為 MTDDH.ipynb。

## 實驗結果

### Keypoint R-CNN

使用 Torchvision 的 ResNet-50 FPN 兩階段模型。每個候選框由分類與框回歸分支判斷骨盆或股骨，關鍵點分支另預測兩個點。沿用原本的 MTDDH 分割、類別配對規則和 MMPose 指標。

```powershell
New-Item -ItemType Directory -Force outputs | Out-Null
Invoke-WebRequest https://download.pytorch.org/models/keypointrcnn_resnet50_fpn_coco-fc266e95.pth -OutFile outputs/keypointrcnn_resnet50_fpn_coco-fc266e95.pth
.\.venv\Scripts\python.exe -m src.dl.keypoint_rcnn train
```

訓練完成後會自動評估 validation 並輸出兩張固定 test 影像的 DEMO。重跑評估或展示時，可以將指令最後的 `train` 改為 `eval` 或 `demo`。設定在 `src/dl/keypoint_rcnn.py` 的 `CONFIG`，結果存到 `outputs/C0_keypoint_rcnn_640/`。

加入 `--imgsz 960` 可訓練、評估或展示 C1。C1 沿用 C0 的預訓練權重、資料分割與訓練設定，只提高輸入尺寸，結果存到 `outputs/C1_keypoint_rcnn_960/`。

```powershell
.\.venv\Scripts\python.exe -m src.dl.keypoint_rcnn train --imgsz 960
```

C0 使用 640 px、batch 4、SGD（學習率 0.005、momentum 0.9）、cosine 學習率排程和 seed 37。以 validation 的 MMPose PCK@0.05 選擇最佳權重，第 11 輪最佳，共跑 16 輪。344 張 validation 影像的 PCK@0.05 為 **81.16%**、NME 為 **0.03432**、平均誤差為 **5.18 px**、Box mAP50–95 為 **0.7800**、Pose mAP50–95 為 **0.9950**。相較 B2，PCK 提高 6.05 個百分點，Box mAP 下降 0.0366。兩組的訓練配方與權重選擇規則不同。

C1 第 7 輪的權重最佳，第 12 輪提前停止。在同一份 validation 上，PCK@0.05 為 **81.54%**、NME 為 **0.03444**、平均誤差為 **5.26 px**、Box mAP50–95 為 **0.7842**、Pose mAP50–95 為 **0.9949**。相較 C0，PCK 增加 0.38 個百分點，平均誤差增加 0.07 px。兩張固定 test DEMO 的平均誤差為 2.06 和 4.60 px，各配對到 8/8 點。

從零初始化的 C2 使用 640 px，整個 backbone 參與訓練。前 3 輪以每批線性提高學習率，從 0.0005 提高到 0.005，之後採 cosine 排程。訓練上限 60 輪，validation PCK@0.05 連續 15 輪未改善時提前停止。

```powershell
.\.venv\Scripts\python.exe -m src.dl.keypoint_rcnn train --scratch
```

C2 的權重、驗證結果與 DEMO 存在 `outputs/C2_keypoint_rcnn_scratch_640/`。重跑評估或展示時，將 `train` 改為 `eval` 或 `demo`，並帶上 `--scratch`。

C2 在第 16 輪取得最佳 validation PCK，第 31 輪提前停止。344 張 validation 影像的 PCK@0.05 為 **78.58%**、NME 為 **0.03728**、平均誤差為 **5.68 px**、Box mAP50–95 為 **0.7514**、Pose mAP50–95 為 **0.9915**。兩張固定 test DEMO 各配對到 8/8 點，平均誤差為 2.74 和 5.89 px，分別輸出 4 框和 6 框。

### RTMPose-S

D0 固定 C1 的偵測框，在各框裁切後用 RTMPose-S 預測兩點。訓練使用 GT 裁切（框放大 1.25 倍、等比例縮放至 192 × 256），驗證與 DEMO 使用 C1 預測框。D1 使用等比例縮放補邊的 320 × 320 整圖，每張圖輸出八點。標註順序按類別及影像中的水平位置組成，整圖推論只讀影像。

兩組使用 MMPose 1.3.2 的 CSPNeXt-S 與 RTMCC head，以 OpenMMLab 的 CSPNeXt-S 權重初始化 backbone。以下指令在專案根目錄執行。D0 需要已訓練的 C1 權重。

```powershell
New-Item -ItemType Directory -Force outputs | Out-Null
Invoke-WebRequest https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/cspnext-s_udp-aic-coco_210e-256x192-92f5a029_20230130.pth -OutFile outputs/cspnext-s-92f5a029.pth
.\.venv\Scripts\python.exe -c "import torch; p=torch.load('outputs/cspnext-s-92f5a029.pth', map_location='cpu', weights_only=False); torch.save({k.removeprefix('backbone.'):v for k,v in p['state_dict'].items() if k.startswith('backbone.')}, 'outputs/cspnext-s-backbone.pt')"
.\.venv\Scripts\python.exe -m src.dl.rtmpose crop
.\.venv\Scripts\python.exe -m src.dl.rtmpose full
```

結果分別存入 `outputs/D0_c1_rtmpose_s/` 和 `outputs/D1_full_rtmpose_s/`。加入 `--eval-only` 會讀取對應的最佳權重並重建評估與 DEMO。D1 依語意點位和 GT 框尺度計算 PCK、NME 與像素誤差。Box 和 Pose mAP 在比較表留空。

| 344 張 validation 影像 | PCK@0.05（MMPose）↑ | NME ↓ | 平均誤差 ↓ | Box mAP50–95 ↑ | Pose mAP50–95 ↑ |
|---|---:|---:|---:|---:|---:|
| C1 原始關鍵點分支 | 81.54% | 0.03444 | 5.26 px | 0.7842 | 0.9949 |
| D0 · C1 框＋RTMPose-S | 75.35% | 0.03950 | 6.05 px | 0.7842 | 0.9949 |
| D1 · 整圖 RTMPose-S | 51.31% | 0.05996 | 9.42 px | N/A | N/A |

兩組各訓練 24 輪，以 validation PCK 選權重。D0 與 D1 的最佳輪次分別為 24、23。D0 在相同 C1 框上的 PCK 較 C1 低 6.19 個百分點。D0 使用 GT 框的診斷結果為 97.09% PCK，顯示裁切來源對結果有很大影響。正式模型比較和 DEMO 使用 C1 的預測框。

### YOLO11-Pose 對照

四組在相同的 344 張 validation 影像上比較。訓練上限為 100 epochs，patience 為 20，batch size 為 16，seed 為 37。

| 實驗 | 模型 | 尺寸 | 實際 epochs | PCK@0.05（MMPose）↑ | NME ↓ | 平均誤差 ↓ | Box mAP50–95 ↑ | Pose mAP50–95 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0_baseline | yolo11n-pose.pt | 640 | 87 | 71.66% | 0.04057 | 6.31 px | 0.8255 | 0.9950 |
| A1_resolution960 | yolo11n-pose.pt | 960 | 74 | 67.79% | 0.04382 | 6.79 px | 0.8256 | 0.9950 |
| B2_yolo11s_640 | yolo11s-pose.pt | 640 | 71 | 75.11% | 0.03884 | 6.02 px | 0.8166 | 0.9950 |
| B3_yolo11s_960 | yolo11s-pose.pt | 960 | 91 | 74.40% | 0.03907 | 5.97 px | 0.8224 | 0.9950 |

在四組 YOLO11-Pose 實驗中，B2 的 PCK@0.05 最高、NME 最低。B3 的平均像素誤差略低，最佳權重來自第 71 輪，於第 91 輪提前停止。在兩張固定 test DEMO 圖上，B3 各配對到 8/8 個點，平均誤差為 2.94 和 5.48 px。

### YOLO26-Pose 對照

B4 使用 `yolo26s-pose.pt`、640 px，沿用 B2 的訓練設定。最佳權重來自第 79 輪，第 99 輪提前停止。在 344 張 validation 影像上，PCK@0.05 為 **83.14%**、NME 為 **0.03219**、平均誤差為 **4.93 px**、Box mAP50–95 為 **0.8162**、Pose mAP50–95 為 **0.9950**。B4 的 PCK 較 B2 高 8.03 個百分點，較 C1 高 1.60 個百分點。兩張固定 test DEMO 各配對到 8/8 點，平均誤差為 2.10 和 5.15 px。輸出存到 `outputs/B4_yolo26s_640/`。

B5 使用相同的 YOLO26s-Pose 設定，輸入改為 960 px。最佳權重來自第 79 輪，第 99 輪提前停止。344 張 validation 影像的 PCK@0.05 為 **82.46%**、NME 為 **0.03219**、平均誤差為 **4.91 px**、Box mAP50–95 為 **0.8127**、Pose mAP50–95 為 **0.9950**。B4 的 PCK 高 0.68 個百分點，仍是以 PCK 選模時的首選。B5 的兩張 test DEMO 各配對到 8/8 點，誤差分別為 2.42 和 4.89 px。輸出存到 `outputs/B5_yolo26s_960/`。

### 整圖 HRNet-W32

E1 使用 384 × 384 整圖輸入與 OpenMMLab 預訓練的 HRNet-W32。熱圖分支預測八個關鍵點與四個框中心，尺寸分支預測各框的寬高。四個輸出位置對應此資料的兩側骨盆與股骨。使用 AdamW、學習率 0.0005、batch 8、最多 30 輪、patience 8，依漏框計錯的 validation PCK@0.05 選權重。第 4 輪最佳，第 12 輪提前停止。

344 張 validation 影像的 MMPose PCK@0.05 為 **71.10%**，NME **0.04155**，平均像素誤差 **6.40 px**，Box mAP50–95 **0.7560**，Pose mAP50–95 **0.9950**。兩張 test DEMO 均預測四框並配對 8/8 點，平均誤差為 3.62 與 6.06 px。

```powershell
New-Item -ItemType Directory -Force outputs | Out-Null
Invoke-WebRequest https://download.openmmlab.com/mmpose/pretrain_models/hrnet_w32-36af842e.pth -OutFile outputs/hrnet_w32-36af842e.pth
.\.venv\Scripts\python.exe -m src.dl.hrnet
```

結果在 `outputs/E1_full_hrnet_w32/`。加上 `--eval-only` 可從既有權重重跑 validation 與 DEMO。

### 整圖 ViTPose-S

F0 使用 OpenMMLab 的 COCO ViTPose-S 權重初始化 backbone，在 320 × 320 整圖上訓練八點熱圖。輸出依影像左、右各排列 ASM、TCC、FHC、MOFM。推論只使用整張影像，評估以標註的解剖點和 GT 框長邊計算 PCK 與 NME。Box 與 Pose mAP 欄位留空。

F0 使用 AdamW、學習率 0.0002、batch 16、seed 37、最多 24 輪、patience 7。第 15 輪最佳，第 22 輪提前停止。344 張 validation 影像的 PCK@0.05 為 **52.98%**、NME 為 **0.05496**、平均像素誤差為 **8.48 px**。兩張固定 test DEMO 的平均誤差為 4.68 和 5.93 px。

```powershell
uv pip install --python .venv/Scripts/python.exe mmpretrain==1.2.0
New-Item -ItemType Directory -Force outputs | Out-Null
Invoke-WebRequest https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/topdown_heatmap/coco/td-hm_ViTPose-small-simple_8xb64-210e_coco-256x192-4c101a76_20230314.pth -OutFile outputs/vitpose-s-coco-4c101a76.pth
.\.venv\Scripts\python.exe -m src.dl.vitpose
```

結果在 `outputs/F0_full_vitpose_s/`。加入 `--eval-only` 可重跑評估和 DEMO。

## 指標

Ultralytics 計算 Box 與 Pose mAP50–95。Section 7 以同類別、IoU ≥ 0.5 一對一配對，每個物件保留兩個關鍵點。MMPose 1.3.2 使用原圖預測與 GT 座標、visibility > 0 的 mask，以及 GT 框長邊計算 PCK@0.05 和 NME。比較表另列漏框計錯的 PCK 與配對覆蓋率。每個解剖點的平均像素誤差只納入有標記且成功配對的點。

原始影像、標註、模型權重與訓練輸出需在本機準備。請將課程資料放入 `dataset/{train,val,test}/{images,labels}`。

MMPose 評估也需要 `xtcocotools==1.14.3`。Windows 若無相符的 wheel，請先安裝 Microsoft C++ Build Tools，並在同一個環境執行：

```powershell
uv pip install --python .venv/Scripts/python.exe cython setuptools wheel
uv pip install --python .venv/Scripts/python.exe --no-build-isolation xtcocotools==1.14.3
```
