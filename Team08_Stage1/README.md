# FactoryVision Stage 1 — Team08

## 組員

- 高群軒（5115056028）
- 李易軒（5115056026）

## 最終模型

最終模型名稱為自建 ScratchCNN，採用 Dropout（p=0.3），選用 S1-E2 第 17 輪權重。
checkpoint 檔名為 stage1_model.pth，模型設定記錄於 config.json。
預訓練來源為無，模型從隨機權重開始訓練。

## 提交包與資料位置

將 Team08_Stage1.zip 解壓後，先進入 Team08_Stage1/。以下所有安裝、訓練與 Validation 指令皆從此目錄執行。
使用 Python 3.12。請先確認 python --version（Linux / macOS 可用 python3.12）。
資料集另外由助教原始 ZIP 解壓，保留指定切分。

    工作目錄/
    ├─ Team08_Stage1/
    │  ├─ stage1_report.pdf
    │  ├─ stage1_model.pth
    │  ├─ config.json
    │  ├─ requirements.txt
    │  ├─ README.md
    │  ├─ src/
    │  └─ results/
    └─ FactoryVision_DataSet/
       └─ STUDENT_PUBLIC/classification/
          ├─ train/<class>/*.png
          └─ validation/<class>/*.png

下列範例使用 ../FactoryVision_DataSet/STUDENT_PUBLIC/classification。
資料位於其他位置時，請將 --data-root 後面的路徑替換為實際 classification 目錄，含空格的路徑需用引號包住。
程式要求六類各 210 張訓練影像與 45 張驗證影像，合計 1,260／270 張。

## Windows PowerShell 安裝

建立獨立虛擬環境，以下直接呼叫其中的 Python。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
~~~

依硬體選擇下列其中一組安裝方式。

CPU，可供一般驗收機器執行 Validation。

~~~powershell
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

NVIDIA CUDA 13.0，適用於支援此版本的顯示卡與驅動。

~~~powershell
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

requirements.txt 的 torch／torchvision 採公開版本號，允許上述 CPU 或 CUDA 套件滿足相同版本要求。
程式自動選擇可用的 CUDA，否則使用 CPU。

## Linux / macOS 安裝

以下為 CPU 驗收流程。macOS 使用預設 PyPI 套件，Linux 使用官方 CPU 索引。

~~~sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
~~~

Linux 安裝。

~~~sh
.venv/bin/python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
~~~

macOS 安裝。

~~~sh
.venv/bin/python -m pip install -r requirements.txt
~~~

Linux 若採 NVIDIA CUDA 13.0，將 CPU 安裝指令的索引換為 https://download.pytorch.org/whl/cu130。
平台與套件選擇依官方說明 https://pytorch.org/get-started/previous-versions/ 。

## Validation

Windows PowerShell。

~~~powershell
.\.venv\Scripts\python.exe -m src.evaluate --config config.json --data-root ../FactoryVision_DataSet/STUDENT_PUBLIC/classification --output validation_check.json
~~~

Linux / macOS。

~~~sh
.venv/bin/python -m src.evaluate --config config.json --data-root ../FactoryVision_DataSet/STUDENT_PUBLIC/classification --output validation_check.json
~~~

指令會依 config.json 載入同目錄的 stage1_model.pth，將完整 270 張影像的指標與逐張預測寫入 validation_check.json。
請與 results/final_validation.json 比對。交付模型為 E2 第 17 輪，指標如下。

| 指標 | Public Validation |
| --- | --- |
| Accuracy | 0.948148 |
| Macro Precision | 0.948770 |
| Macro Recall | 0.948148 |
| Macro F1 | 0.948302 |

影像皆轉為灰階 200 × 200，以 mean 0.5、std 0.5 正規化。
模型輸出順序為 crazing、inclusion、patches、pitted_surface、rolled_in_scale、scratches。

## 完整重新訓練

Windows PowerShell。

~~~powershell
.\.venv\Scripts\python.exe -m src.train --data-root ../FactoryVision_DataSet/STUDENT_PUBLIC/classification --output-root reruns/run_01/results --run all --epochs 20
.\.venv\Scripts\python.exe -m src.evaluate --config reruns/run_01/config.json --data-root ../FactoryVision_DataSet/STUDENT_PUBLIC/classification --output reruns/run_01/validation_check.json
~~~

Linux / macOS。

~~~sh
.venv/bin/python -m src.train --data-root ../FactoryVision_DataSet/STUDENT_PUBLIC/classification --output-root reruns/run_01/results --run all --epochs 20
.venv/bin/python -m src.evaluate --config reruns/run_01/config.json --data-root ../FactoryVision_DataSet/STUDENT_PUBLIC/classification --output reruns/run_01/validation_check.json
~~~

每次重跑請將 run_01 換成新的資料夾名稱。全部實驗會寫入指定的 results/，
選出的最終模型 stage1_model.pth 與 config.json 則寫入該 results/ 的上一層，也就是 reruns/run_01/。

可將 --run all 改為 S1-T、S1-E1、S1-E2、S1-E3 或 S1-E4 以單跑實驗。
只有 --run all 會完成五組比較並從 E2–E4 自動選出最終改進 CNN。
完整 CPU 訓練所需時間較長。

## 實驗設定與證據

S1-T 使用灰階 64 × 64 像素特徵，依序經訓練集擬合的 StandardScaler、PCA（100 個主成分、randomized）與 RBF SVM（C=10、gamma=scale）。
四組 CNN 均從頭訓練，使用相同骨架、Adam、learning rate 0.001、batch 32、weight decay 0、20 epochs 與 seed 42。
E1 為基線，E2 加 Dropout（p=0.3），E3 加資料增強，E4 同時開啟兩者。
資料增強為水平與垂直翻轉（各 p=0.5）及正負 10 度隨機旋轉，僅於訓練使用。
每組以驗證 Macro F1 最大的一輪選 checkpoint，同分選較早一輪。

| 實驗 | Public Validation Macro F1 |
| --- | --- |
| S1-T | 0.770984 |
| S1-E1 | 0.955464 |
| S1-E2 | 0.948302 |
| S1-E3 | 0.924826 |
| S1-E4 | 0.936132 |

results/<run_id>/ 保存設定、指標與逐張預測。CNN 另有逐 epoch 的 history.json、selection.json、best.pth、曲線及混淆矩陣。
results/final_validation.json 為交付權重的重新驗證結果。報告為根目錄的 stage1_report.pdf。
助教指定切分中 TRN_0504 與 VAL_0101 為相同影像，本實驗保留原切分，報告已揭露。

## 環境紀錄與驗證範圍

原始訓練使用 Windows、Python 3.12.14、PyTorch 2.9.1+cu130、torchvision 0.24.1+cu130 及 NVIDIA GeForce RTX 5090。
其餘直接依賴版本保留於 requirements.txt。不同硬體與套件建置可能造成浮點結果及重新訓練結果差異。
CPU、Linux 與 macOS 的安裝指令依官方套件發布方式提供。此版尚未完成這些平台從網路下載套件的全新安裝驗證。

2026-12-04 本機驗證紀錄：將正式 ZIP 解壓至新的 Team08_Stage1/，依上列相鄰資料目錄布局執行 Validation。使用已有的獨立 Windows 驗證環境（Python 3.12.14、PyTorch 2.9.1+cu130、torchvision 0.24.1+cu130），訓練入口 --help 可執行，270 張影像的全部指標與逐張預測均與 results/final_validation.json 一致。此檢查沿用已有套件環境，尚未重新下載套件建立全新環境，也未重跑完整訓練。
