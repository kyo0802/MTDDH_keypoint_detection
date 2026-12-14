# MTDDH 小兒骨盆關鍵點偵測

[MTDDH.ipynb](MTDDH.ipynb) 收錄 G9 的完整流程。單一 YOLO26m-Pose 在每張 X-ray 上偵測左右骨盆與股骨，並預測 ASM、TCC、FHC、MOFM 四種解剖點。資料集 DOI 為 10.57760/sciencedb.24372（CC BY 4.0）。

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

預設直接載入本機 G9 權重，依序執行即可查看資料、訓練曲線、評估和錯誤案例。展示時可單獨執行最後的 DEMO。若需重新訓練，將 RUN_TRAINING 設成 True 再依序執行。

預訓練權重放在 `weights/pretrained/`，訓練輸出在 `outputs/`。

## Demo GUI

期末 Demo 評分程式在 [MTDDH_GUI](MTDDH_GUI/README.md)，使用 G9 權重，詳見該資料夾的說明。

## 實驗紀錄

G9 使用 640 px 訓練，704 px 搭配水平翻轉推論。347 張 test 影像的 MMPose PCK@0.05 為 87.01%，NME 為 0.02950，Pose mAP50–95 為 0.9931。

- [歷次模型實驗與指標說明](EXPERIMENT_HISTORY.md)
- [單模型比較](outputs/S2_single_sweep/SUMMARY.md)
- [超參數實驗](outputs/T0_yolo_ablation/SUMMARY.md)
