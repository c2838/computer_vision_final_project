# FactoryVision Stage 3｜YOLO11n

請在本目錄執行以下命令。使用 Python 3.12，並以助教提供的 ZIP 為唯一訓練資料。首次訓練會下載 Ultralytics 公開的 COCO 預訓練 YOLO11n 權重。

本次最終模型是 YOLO11n，以第 47 個 epoch 的權重作為 `stage3_model.pt`。正式實驗使用 Python 3.12.14、PyTorch 2.15.0、Torchvision 0.29.2 與 Ultralytics 8.4.220。推論時，影像以 RGB 載入，Ultralytics 以 `imgsz=640` 做等比例縮放與必要的補邊，並將像素值除以 255，轉為 0–1。

## 1. 建立環境與檢查原始框

```zsh
# 建立獨立環境並安裝 Stage 3 套件。
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 將引號內的值改成 ZIP 的路徑。相對路徑和有空白的路徑也可以。
dataset_zip='/path/to/FactoryVision_DataSet.zip'
python src/prepare_data.py --zip "$dataset_zip" --out work/data
```

檢查 `work/data/data_checks.json`。Train／Validation 應分別是 1,260／270 張。打開 `work/data/annotation_previews/` 的六張圖核對框的位置與類別，其中應包含 Validation 的 `VAL_0001.png` 多框案例。

## 2. 跑一個 epoch

```zsh
# 建立固定的 32 張 Train／24 張 Validation 小樣本。
python src/prepare_data.py --zip "$dataset_zip" --out work/smoke_data --smoke
# --device 可改成 mps 或 NVIDIA CUDA 裝置編號，例如 0。
python src/train.py --data work/smoke_data --out work/smoke_train --smoke --device cpu
python src/evaluate.py --data work/smoke_data --checkpoint work/smoke_train/stage3_model.pt --out work/smoke_eval --smoke --device cpu
```

確認 train loss 為有限值，`work/smoke_eval/metrics.json` 有 24 張 Validation 的結果，`examples/` 有對照圖。小樣本分數供流程驗證。若裝置記憶體不足，用新的輸出目錄加 `--batch 4` 重跑訓練。每個輸出路徑應為新目錄，以保留前一次結果。

## 3. 正式訓練與驗證

```zsh
# 先以試跑確認裝置與 batch size，再使用完整切分訓練。
python src/train.py --data work/data --out work/train --device cpu --imgsz 640 --batch 8 --epochs 50 --patience 15 --seed 42
python src/evaluate.py --data work/data --checkpoint work/train/stage3_model.pt --out work/eval_sweep --imgsz 640 --device cpu
```

`work/train/training.json` 記錄裝置、套件及設定，Ultralytics 產出的紀錄在 `work/train/ultralytics/`。提交模型取自 trainer 的 `best.pt`，排序依當次 Ultralytics 版本的 validation fitness。評估用原圖像素座標，`metrics.json` 的 mAP@0.5 使用低信心分數下限 0.001。報告的 Precision／Recall 採 `thresholds.csv` 選出的操作點，固定 NMS IoU 0.70，依同類別、配對 IoU ≥ 0.50 統計全體 TP、FP、FN。mAP@0.5 與操作點 Precision／Recall 各自使用紀錄中的方法。

正式報告使用 `work/eval_sweep` 的八組門檻比較，最終信心門檻為 0.30，NMS IoU 為 0.70。已有正式結果時可直接用該目錄打包。若要重新跑評估，請用新的輸出目錄，並確認結果與報告相符。

## 4. 寫報告與打包

- 從 `training.json` 和訓練紀錄取 detector、backbone、預訓練來源、實際設定和選模依據。
- 從 `metrics.json` 和 `thresholds.csv` 取 Precision、Recall、mAP@0.5、每張推論時間及門檻比較。記錄硬體、輸入尺寸、batch 和計時範圍。
- 放入 `examples/` 至少 10 張標註與預測對照圖。從 `failure_candidates.json` 及 `failures/` 挑至少 5 個案例，人工檢查框與影像後說明錯誤原因。若候選不足，先確認結果與門檻設定，依實際觀察據實報告。
- 說明 IoU、confidence threshold 和 NMS 各自的作用，以及漏檢、誤報、速度對產線決策的影響。把完成的報告存成 `stage3_report.pdf`。

```zsh
# 使用第 08 組與正式八門檻評估結果，產生 config 和 Team08_Stage3.zip。
python src/package.py --team 08 --train work/train --evaluation work/eval_sweep --report stage3_report.pdf --out work/submission
```

把 ZIP 解壓到乾淨目錄後，在 ZIP 的根資料夾安裝 `requirements.txt`，再執行第 1 節準備資料與下方命令。將輸入尺寸改成 `config.json` 的值，裝置用與報告相同的設定。ZIP 內的 README 末尾列出正式提交使用的訓練參數。

```zsh
# 從提交包載入附上的 checkpoint，重跑完整 270 張 Validation。
python src/evaluate.py --data work/data --checkpoint stage3_model.pt --out work/recheck --imgsz 640 --device cpu
```

確認 Precision、Recall、mAP@0.5 與報告在相同評估條件下吻合，再交給易軒複核。

## 本次正式提交

Python 3.12.14。

- imgsz = 640
- epochs = 50
- batch = 8
- patience = 15
- seed = 42
- device = cpu
- workers = 0
- deterministic = True
- iou = 0.7
- plots = True
- checkpoint = stage3_model.pt
- pretrained = Ultralytics YOLO11n COCO (https://docs.ultralytics.com/models/yolo11/)
- confidence = 0.3
- NMS IoU = 0.7
