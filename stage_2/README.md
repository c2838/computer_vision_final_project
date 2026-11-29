# FactoryVision Stage 2｜群軒的 DenseNet121 實驗

在本目錄執行命令。先將助教的資料 ZIP 解壓至工作目錄。以下 `classification_dir` 填實際的 `STUDENT_PUBLIC/classification` 路徑，底下應有 `train` 與 `validation`。首次訓練會下載 Torchvision 官方 DenseNet121 ImageNet-1K 權重。

## 1. 建立環境並試跑兩種策略

```zsh
# 用獨立的 Python 3.12 環境，避免和 Stage 3 的套件混用。
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 改成實際的分類資料目錄。CUDA 裝置在這裡寫成 cuda:0。
classification_dir='/path/to/STUDENT_PUBLIC/classification'
device=cpu

# 各自使用每類 4 張 Train／2 張 Validation 跑一個 epoch，再重載權重。
for strategy in feature_extraction full_finetuning; do
  python src/train.py --data "$classification_dir" --strategy "$strategy" --out "work/smoke_${strategy}_train" --device "$device" --smoke &&
  python src/evaluate.py --data "$classification_dir" --checkpoint "work/smoke_${strategy}_train/densenet121.pth" --out "work/smoke_${strategy}_eval" --device "$device" --smoke || break
done
```

兩組的 `strategy_checks.json` 都應顯示分類頭有更新。主幹的代表性卷積權重應只在 `full_finetuning` 更新。各組 `metrics.json` 應有 12 張驗證影像，並吻合 checkpoint 記錄的 Macro F1。

## 2. 和易軒確認後執行正式實驗

預設使用 RGB、直接 resize 至 224×224、ImageNet mean／std、AdamW、batch 16、20 epochs、learning rate 0.0003、weight decay 0.0001、seed 42。每個策略以最高 Validation Macro F1 選模型，同分取較早 epoch。若共同設定有調整，兩組使用同一套設定，並在命令中帶入核對後的參數。

```zsh
# 確認共用設定後，正式訓練各策略並驗證 270 張固定 Validation。
for strategy in feature_extraction full_finetuning; do
  python src/train.py --data "$classification_dir" --strategy "$strategy" --out "work/${strategy}_train" --device "$device" --shared-settings-confirmed &&
  python src/evaluate.py --data "$classification_dir" --checkpoint "work/${strategy}_train/densenet121.pth" --out "work/${strategy}_eval" --device "$device" || break
done
```

## 3. 核對並交接給易軒

- 每組交付 `training.json`、`strategy_checks.json`、`history.csv`、`curves.png`、`densenet121.pth`、`metrics.json`、`confusion_matrix.csv`、`confusion_matrix.png`。
- 確認每組混淆矩陣加總 270，評估重載後的 Macro F1 對得上訓練紀錄。比較表使用 Accuracy、Macro Precision／Recall／F1、總參數量、可訓練參數量、checkpoint 大小和推論時間。
- 推論時間為相同裝置上、batch 1、已前處理 tensor 的模型 forward。和 ResNet18 比速度時，兩邊使用相同裝置與計時範圍。
- 易軒合併四組結果後共同選模。若選 DenseNet121，把相應 checkpoint 和 `training.json` 的模型設定提供給易軒，供他納入正式的 `stage2_model.pth` 與 `config.json`。
