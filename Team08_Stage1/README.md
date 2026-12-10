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
    │  └─ src/
    └─ FactoryVision_DataSet/
       └─ STUDENT_PUBLIC/classification/
          ├─ train/<class>/*.png
          └─ validation/<class>/*.png

下列範例使用 ../FactoryVision_DataSet/STUDENT_PUBLIC/classification。
資料位於其他位置時，請將 --data-root 後面的路徑替換為實際 classification 目錄，含空格的路徑需用引號包住。
程式要求六類各 210 張訓練影像與 45 張驗證影像，合計 1,260／270 張。

## 安裝與建立全新環境

本提交包的一般訓練與 Validation 使用 Python 3.12、PyTorch 2.9.1、Torchvision 0.24.1，其餘依賴版本見 requirements.txt。請在解壓後的 Team08_Stage1 根目錄建立全新虛擬環境，再依下列指令安裝。執行不要求特定作業系統、CUDA build 或 GPU。安裝時須能連接套件來源。

Windows PowerShell：

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
~~~

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
~~~

Linux / macOS shell：

~~~sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
~~~

~~~sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
~~~

`requirements.txt` 使用公開版本號，未限定 GPU 或特定 CUDA build。只需要 CPU 或需要其他加速裝置時，依 PyTorch 官方安裝選擇器 https://pytorch.org/get-started/locally/ 挑選與平台及本檔版本相容的安裝方式，再執行其餘依賴安裝與 `pip check`。程式自動選擇可用的 CUDA，否則使用 CPU；完整 Validation 不要求 GPU。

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
交付模型為 E2 第 17 輪，請將執行結果與下表及報告中的指標比對。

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
.\.venv\Scripts\python.exe -m src.train --data-root ../FactoryVision_DataSet/STUDENT_PUBLIC/classification --output-root reruns/run_01/experiments --run all --epochs 20
.\.venv\Scripts\python.exe -m src.evaluate --config reruns/run_01/config.json --data-root ../FactoryVision_DataSet/STUDENT_PUBLIC/classification --output reruns/run_01/validation_check.json
~~~

Linux / macOS。

~~~sh
.venv/bin/python -m src.train --data-root ../FactoryVision_DataSet/STUDENT_PUBLIC/classification --output-root reruns/run_01/experiments --run all --epochs 20
.venv/bin/python -m src.evaluate --config reruns/run_01/config.json --data-root ../FactoryVision_DataSet/STUDENT_PUBLIC/classification --output reruns/run_01/validation_check.json
~~~

每次重跑請將 run_01 換成新的資料夾名稱。全部實驗會寫入指定的 reruns/run_01/experiments/，
選出的最終模型 stage1_model.pth 與 config.json 則寫入該輸出目錄的上一層，也就是 reruns/run_01/。

可將 --run all 改為 S1-T、S1-E1、S1-E2、S1-E3 或 S1-E4 以單跑實驗。
只有 --run all 會完成五組比較並從 E2–E4 自動選出最終改進 CNN。
完整 CPU 訓練所需時間較長。

## 實驗設定與結果摘要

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

五組實驗比較、訓練曲線、混淆矩陣與最終權重的驗證結果詳見根目錄的 stage1_report.pdf。
提交包提供模型、設定與執行程式，未附原始實驗紀錄；可依前述指令另行產生新的訓練與驗證輸出。
助教指定切分中 TRN_0504 與 VAL_0101 為相同影像，本實驗保留原切分，報告已揭露。

## 環境紀錄與驗證範圍

原始實驗在 Python 3.12 上完成，一般訓練與分類驗證依賴版本記錄於 requirements.txt。不同硬體與套件建置可能造成浮點結果及重新訓練結果差異。

交付權重的 270 張驗證影像指標列於本說明及報告；逐張預測可執行前述 Validation 指令另行產生。先前的結果核對不等於上述從網路安裝依賴的全新環境驗證，也不等於重跑全部訓練；CPU、Linux、macOS 的新環境安裝與完整重新訓練仍須由使用者按實際平台執行。

## 正式權重的單張推論計時結果

既有正式 S1-E2 第 17 輪權重的平均單張推論時間為 **0.421178 ms／張**（約 0.42 ms／張），詳見報告第 13 頁第 6 節；報告共 14 頁。
此為既有實驗量測，本次整理未重新訓練、執行分類評估或補測，也未變更模型與上述數值。

以下為報告中歷史計時結果的量測環境，與本提交包的一般安裝版本不同，不作為安裝或執行要求。
原量測使用 RTX 5090、Windows 11、PyTorch 2.15.0+cu132、Torchvision 0.29.2+cu132。
沿用 Stage 2 的前 50 張驗證影像順序，以 batch 1、暖機 5 次後量測模型 forward 與 GPU 同步，排除讀圖、前處理及輸入傳輸，因此不代表端到端延遲。
不同硬體或執行環境的另次量測不可直接視為原 S1／S2 的同條件對照；原 S2 對照為既有 2.033664 ms／張，並非本次重測。

本提交包可依前述指令執行模型訓練與完整 Validation。報告所需的訓練曲線及混淆矩陣已收錄於 stage1_report.pdf。

src/benchmark_inference.py 與 src/plots.py 為歷史實驗的輔助工具，需另備原始實驗紀錄；本提交包未附這些紀錄，因此不提供直接執行上述工具的步驟。執行主要訓練與 Validation 不需要這些歷史紀錄。
