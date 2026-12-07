# Team08 FactoryVision Stage 2

本說明以 `Team08_Stage2.zip` 解壓後的 `Team08_Stage2/` 根目錄及全新 Python 環境為準。所有命令均在此根目錄執行，無須修改程式。

## 1. 最終模型與內容

- 最終模型：ResNet18，Full Fine-tuning，六類分類，報告 S2-E2 第 3 個 epoch。
- 根目錄權重：`stage2_model.pth`；`config.json` 與該 checkpoint 一致。
- 預訓練：Torchvision `ResNet18_Weights.IMAGENET1K_V1`，https://download.pytorch.org/models/resnet18-f37072fd.pth 。評估提交權重不需下載預訓練模型；重新訓練首次需要網路下載。
- 完整 Validation：270 張，Accuracy / Macro Precision / Macro Recall / Macro F1 均為 1.0000。
- 必要檔案：`stage2_report.pdf`、`stage2_model.pth`、`config.json`、`requirements.txt`、`README.md`、`src/`。另附 `tests/` 及 `work/resnet18_formal/`、`work/densenet121_formal/` 四組正式證據。
- 提交包不包含已安裝的 Python 環境、資料集、下載快取或試跑結果。

## 2. 建立乾淨環境

使用 Python 3.12（已測試 3.12.14），在新解壓目錄建立新的 `env`。主要框架為 PyTorch 2.15.0、Torchvision 0.29.2、Matplotlib 3.11.2；依賴採公開版本號，不限定 GPU 或 CUDA build。

Windows Command Prompt：

```bat
cd Team08_Stage2
python -m venv env
env\Scripts\activate.bat
```

macOS / Linux shell：

```sh
cd Team08_Stage2
python3 -m venv env
. env/bin/activate
```

啟用新環境後，以下安裝命令跨平台共用：

```sh
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Windows / Linux 只需 CPU 時，可改採以下安裝流程；與上方流程擇一即可：

```sh
python -m pip install --upgrade pip
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

安裝需要網路，不使用私人 wheel、本機套件路徑或 editable install。若需要 GPU，依 PyTorch 官方選擇器 https://pytorch.org/get-started/locally/ 安裝與裝置相容的同版本框架，不固定 CUDA 組合。

## 3. 放置助教資料

將助教提供的資料解壓至根目錄 `data/`，確保結構如下（資料不隨提交包附送）：

```text
data/STUDENT_PUBLIC/classification/
  train/
    crazing/ inclusion/ patches/ pitted_surface/ rolled_in_scale/ scratches/
  validation/
    crazing/ inclusion/ patches/ pitted_surface/ rolled_in_scale/ scratches/
```

每類 Train 210 張、Validation 45 張，總計 1,260 / 270 張。若資料放在其他位置，只調整命令的 `--data` 至實際 `classification` 目錄，不修改程式或類別名稱。

## 4. 完整 Validation（CPU 預設）

```sh
python src/evaluate.py --data data/STUDENT_PUBLIC/classification --checkpoint stage2_model.pth --out validation_output --device cpu --batch 16
```

此命令完整評估 270 張，不加 `--smoke`。checkpoint 以提交根目錄相對路徑載入，程式先載入 CPU 再移至指定裝置，不要求特定顯示卡。成功後產生 `validation_output/metrics.json`、`confusion_matrix.csv`、`confusion_matrix.png`。預期四項指標為 1.0000，混淆矩陣各類對角線 45、其餘 0，並核對 checkpoint 記錄的 Macro F1。

輸出目錄須尚未存在；再次執行請改用新的 `--out`，例如 `validation_output_2`。若有可用加速裝置，可將 `--device cpu` 改為 `--device cuda:0` 或 `--device mps`。GPU 不是 CPU 驗證的前提；不同裝置的時間不需相同。

## 5. 前處理與類別順序

- RGB、直接縮放 224 × 224，不做 center crop。
- 像素轉為 0 至 1，使用 mean `(0.485, 0.456, 0.406)`、std `(0.229, 0.224, 0.225)` 正規化。
- 類別 ID：`0 crazing`、`1 inclusion`、`2 patches`、`3 pitted_surface`、`4 rolled_in_scale`、`5 scratches`。
- 依助教確認與團隊決定，維持原切分及 `TRN_0504.png` / `VAL_0101.png` 重複影像，詳見報告。

## 6. 重跑四組訓練與驗證

共同設定：seed 42、batch 16、20 epochs、AdamW、lr 0.0003、weight_decay 0.0001。每組重新載入 ImageNet 主幹並初始化分類頭；驗證集不參與梯度更新。無額外增強、scheduler、early stopping。以最高 Validation Macro F1 選模，同分保留較早 epoch。凍結主幹時亦凍結主幹 BatchNorm 統計量。

先檢查模型行為（無需下載權重）：

```sh
python -m unittest discover -s tests -v
```

下列命令在啟用的任一 shell 均可執行。CPU 可用但正式訓練較耗時；有加速裝置時可一致調整四組的 `--device`。新結果放在 `reruns/`，不覆寫原始正式成果。每條命令成功後再執行下一條。

```sh
python src/train.py --data data/STUDENT_PUBLIC/classification --architecture ResNet18 --strategy feature_extraction --out reruns/S2-E1_train --device cpu --seed 42 --batch 16 --epochs 20 --lr 0.0003 --weight-decay 0.0001 --shared-settings-confirmed
python src/train.py --data data/STUDENT_PUBLIC/classification --architecture ResNet18 --strategy full_finetuning --out reruns/S2-E2_train --device cpu --seed 42 --batch 16 --epochs 20 --lr 0.0003 --weight-decay 0.0001 --shared-settings-confirmed
python src/train.py --data data/STUDENT_PUBLIC/classification --architecture DenseNet121 --strategy feature_extraction --out reruns/S2-E3_train --device cpu --seed 42 --batch 16 --epochs 20 --lr 0.0003 --weight-decay 0.0001 --shared-settings-confirmed
python src/train.py --data data/STUDENT_PUBLIC/classification --architecture DenseNet121 --strategy full_finetuning --out reruns/S2-E4_train --device cpu --seed 42 --batch 16 --epochs 20 --lr 0.0003 --weight-decay 0.0001 --shared-settings-confirmed

python src/evaluate.py --data data/STUDENT_PUBLIC/classification --checkpoint reruns/S2-E1_train/resnet18.pth --out reruns/S2-E1_eval --device cpu
python src/evaluate.py --data data/STUDENT_PUBLIC/classification --checkpoint reruns/S2-E2_train/resnet18.pth --out reruns/S2-E2_eval --device cpu
python src/evaluate.py --data data/STUDENT_PUBLIC/classification --checkpoint reruns/S2-E3_train/densenet121.pth --out reruns/S2-E3_eval --device cpu
python src/evaluate.py --data data/STUDENT_PUBLIC/classification --checkpoint reruns/S2-E4_train/densenet121.pth --out reruns/S2-E4_eval --device cpu
```

只檢查訓練流程時，可用小樣本試跑（24 張 Train、12 張 Validation、1 epoch）：

```sh
python src/train.py --data data/STUDENT_PUBLIC/classification --architecture ResNet18 --strategy full_finetuning --out smoke_check/train --device cpu --smoke
python src/evaluate.py --data data/STUDENT_PUBLIC/classification --checkpoint smoke_check/train/resnet18.pth --out smoke_check/eval --device cpu --smoke
```

DenseNet121 試跑改用 `--architecture DenseNet121`，驗證 checkpoint 名改為 `densenet121.pth`；兩種策略皆可試跑。小樣本不能代替完整 Validation。

## 7. 原始成果與計時條件

| 實驗 | 架構／策略 | 最佳 epoch | Accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| S2-E1 | ResNet18／凍結主幹 | 10 | 0.9925926 | 0.9925921 |
| S2-E2 | ResNet18／全模型微調 | 3 | 1.0000000 | 1.0000000 |
| S2-E3 | DenseNet121／凍結主幹 | 9 | 1.0000000 | 1.0000000 |
| S2-E4 | DenseNet121／全模型微調 | 1 | 1.0000000 | 1.0000000 |

各組有 training.json、history.csv、strategy_checks.json、checkpoint、curves.png、metrics.json、confusion_matrix.csv、confusion_matrix.png。訓練／驗證日誌、環境盤點及四組彙整提供回查證據。

報告原始 GPU 計時使用 RTX 5090，屬實驗條件而非執行要求。batch 1、同裝置、相同前 50 張驗證圖，暖機 5 次後只量 forward 與裝置同步，排除前處理與輸入傳輸。若更換裝置，應在同裝置重測四組，不直接混用 CPU／GPU 時間。實際 build 與裝置資訊保留在原始實驗 JSON，不作為安裝限制。
