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

## 安裝與建立全新環境

在新解壓的 `Team08_Stage1/` 建立獨立環境；以下範例不依賴作者電腦上的環境、快取或顯示卡。使用 Python 3.12，安裝時須能連接套件來源。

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

原始實驗在 Python 3.12 上完成，一般訓練與分類驗證依賴版本記錄於 requirements.txt；計時工具的依賴以相同的一般依賴為基礎，詳見下節。不同硬體與套件建置可能造成浮點結果及重新訓練結果差異。

正式檔案的 270 張驗證影像指標與逐張預測記錄於 results/final_validation.json。先前的結果核對不等於上述從網路安裝依賴的全新環境驗證，也不等於重跑全部訓練；CPU、Linux、macOS 的新環境安裝與完整重新訓練仍須由使用者按實際平台執行。

## 正式權重的單張推論計時結果

既有正式 S1-E2 第 17 輪權重的平均單張推論時間為 **0.421178 ms／張**（約 0.42 ms／張），報告位於第 13 頁第 6 節，報告共 14 頁。
這是已保存的歷史實測結果。本版僅修正計時工具與文件，未重新訓練、執行分類評估或補測，也沒有更動原始平均值或 50 筆逐張時間。
證據在 results/inference_timing_20261210/metrics.json、per_image_times.csv；原本 S2 來源副本與環境紀錄亦保留。

### 可攜安裝與執行

一般 Validation 沿用前文的 requirements.txt。計時工具使用 requirements-timing.txt，內容引用相同的 requirements.txt，另加入跨平台時區資料 tzdata；不再要求另外一組框架版本。
依賴皆採公開版本號，不固定 Windows、CUDA build、特定 GPU 或作者既有虛擬環境。預設裝置為 CPU；不需要 GPU、CUDA 或 nvidia-smi 即可執行計時工具。
下列示範在解壓後 Team08_Stage1 根目錄建立全新的計時環境，所有命令均明確指定該環境的 Python。

Windows PowerShell：

```powershell
python -m venv .venv-timing
.\.venv-timing\Scripts\python.exe -m pip install --upgrade pip
.\.venv-timing\Scripts\python.exe -m pip install -r requirements-timing.txt
.\.venv-timing\Scripts\python.exe -m pip check
.\.venv-timing\Scripts\python.exe -B -m src.benchmark_inference --device cpu --data-root ../FactoryVision_DataSet/STUDENT_PUBLIC/classification --s2-evaluate results/inference_timing_20261210/s2_evaluate_reference.py --s2-metrics results/inference_timing_20261210/s2_reference_metrics.json --s2-manifest results/inference_timing_20261210/s2_run_manifest.json --out results/inference_timing_recheck_01
```

Linux / macOS shell：

```sh
python3.12 -m venv .venv-timing
.venv-timing/bin/python -m pip install --upgrade pip
.venv-timing/bin/python -m pip install -r requirements-timing.txt
.venv-timing/bin/python -m pip check
.venv-timing/bin/python -B -m src.benchmark_inference --device cpu --data-root ../FactoryVision_DataSet/STUDENT_PUBLIC/classification --s2-evaluate results/inference_timing_20261210/s2_evaluate_reference.py --s2-metrics results/inference_timing_20261210/s2_reference_metrics.json --s2-manifest results/inference_timing_20261210/s2_run_manifest.json --out results/inference_timing_recheck_01
```

資料集不隨包交付；位置不同時僅調整 --data-root，含空格的路徑加引號。
輸出目錄必須尚未存在；再次執行請換成 recheck_02 等新目錄，不得覆蓋原紀錄。
本版修訂沒有實際執行上述計時命令；它們僅供讀者日後執行。

### 裝置選擇與結果解讀

- `--device cpu`：預設值，在 CPU 計時。
- `--device auto`：優先選可用 CUDA，其次可用 MPS，否則 CPU。
- `--device cuda:0` 或 `--device mps`：選用可用加速裝置，不檢查顯示卡型號或 CUDA build；若指定的後端不可用，提示改用 cpu／auto。
- 使用加速裝置時依 PyTorch 官方安裝選擇器 https://pytorch.org/get-started/locally/ 安裝相同公開版本且相容平台的框架即可；GPU 不是安裝前提。
- 保留 S2 的前 50 張取樣順序、batch 1、暖機 5 次與 forward／同步計時範圍。CPU 無非同步 GPU 同步步驟；排除讀圖、前處理及輸入傳輸。
- 原歷史量測環境是 RTX 5090、Windows 11、PyTorch 2.15.0+cu132、Torchvision 0.29.2+cu132。這些字串只作來源紀錄，不再作執行門檻。
- 新執行結果記錄實際 device、hardware、system、torch、torchvision、CUDA build，並以 historical_environment_differences 列出與歷史紀錄的差異，不因差異停止。
- 不同環境的新數字不可直接拿來計算原 RTX 5090 S1／S2 加速比。即使記錄欄位相同，也不保證所有執行狀態一致。原 S2 對照仍是既有 2.033664 ms／張，本次未重測。
- nvidia-smi 僅作選用 CUDA 診斷；未安裝或命令失敗不阻止保存結果。

### 驗證範圍

本版做了無模型執行的裝置選擇、環境差異與缺少 nvidia-smi 測試，以及語法、指令、PDF、ZIP 和原始證據雜湊核對。
未做新版的乾淨環境網路安裝、完整訓練、分類評估或推論計時；不宣稱已完成上述實測。
