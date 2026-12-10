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

原始實驗在 Python 3.12 上完成，一般訓練與分類驗證依賴版本記錄於 requirements.txt；推論計時使用另一套環境，詳見下節。不同硬體與套件建置可能造成浮點結果及重新訓練結果差異。

正式檔案的 270 張驗證影像指標與逐張預測記錄於 results/final_validation.json。先前的結果核對不等於上述從網路安裝依賴的全新環境驗證，也不等於重跑全部訓練；CPU、Linux、macOS 的新環境安裝與完整重新訓練仍須由使用者按實際平台執行。

## 正式權重的單張推論計時結果

S1-E2 第 17 輪正式權重的平均單張推論時間為 **0.421178 ms／張**（可寫為 0.42 ms／張）。
報告共 14 頁，單張推論時間與計時摘要已整合於第 13 頁「6. 結論與部署評估」。完整環境與重現指令見本 README 及 results/inference_timing_20261210/，不另列附錄。
原始 50 筆時間、影像順序與 SHA-256 存於 results/inference_timing_20261210/metrics.json 與 per_image_times.csv。
計時：同 S2 列舉順序的前 50 張驗證影像，batch 1、首張暖機 5 次；只計 forward 與 GPU 同步，排除前處理與輸入傳輸。
S2 對照仍引用既有 2.033664 ms／張，本次修訂未執行訓練、分類評估或計時。

### 一般驗證與計時重現使用不同環境

| 用途 | 依賴檔 | 裝置要求 |
| --- | --- | --- |
| S1 訓練、分類 Validation | requirements.txt：torch 2.9.1、torchvision 0.24.1 等 | 可使用 CPU；不要求 Windows、CUDA 或 GPU |
| 選用：原計時條件重現 | requirements-timing.txt：torch 2.15.0、torchvision 0.29.2、Pillow 13.0.0、tzdata 2026.6 | 原計時程式會檢查 RTX 5090 與歷史框架 build |

兩份依賴檔為獨立環境，**不要在同一個環境依序安裝兩份檔案**。不需要重現 GPU 計時時，只使用前面的 requirements.txt、.venv 與 src.evaluate 即可。
依賴檔僅使用公開版本號，未固定作業系統、私人 wheel、CUDA build 或作者本機環境。

歷史計時環境實際為 Windows 11、Python 3.12.14、RTX 5090、PyTorch 2.15.0+cu132、Torchvision 0.29.2+cu132、CUDA 13.2。
這是量測來源紀錄，不是一般 S1 安裝限制。計時程式保留原始嚴格檢查：沒有 CUDA／RTX 5090，或框架 build 與 s2_run_manifest.json 不同時，會拒絕執行，避免將不同條件的新結果誤當原對照。
安裝公開版本號並不保證取得相同 CUDA build。若要選用此重現流程，請先依 PyTorch 官方安裝選擇器 https://pytorch.org/get-started/locally/ ，在下列新建計時環境中安裝與歷史紀錄相同的 CUDA 框架 build，再安裝 requirements-timing.txt。
官方來源若不提供相符版本／build，該條件即無法重現；仍可執行一般 CPU Validation，也可直接查閱隨包保留的原始計時證據。不得把 CPU 或其他 GPU 的數字當作 RTX 5090 對照。

### 選用計時環境：從解壓後根目錄建立

以下僅供未來重現。本次修訂沒有執行這些安裝或計時步驟。
資料集位置沿用前面的相對路徑；如有空格，請將 --data-root 後的路徑加上引號。

Windows PowerShell：

```powershell
python -m venv .venv-timing
.\.venv-timing\Scripts\python.exe -m pip install --upgrade pip
```

完成上段所述的相符框架安裝後：

```powershell
.\.venv-timing\Scripts\python.exe -m pip install -r requirements-timing.txt
.\.venv-timing\Scripts\python.exe -m pip check
.\.venv-timing\Scripts\python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
.\.venv-timing\Scripts\python.exe -B -m src.benchmark_inference --data-root ../FactoryVision_DataSet/STUDENT_PUBLIC/classification --s2-evaluate results/inference_timing_20261210/s2_evaluate_reference.py --s2-metrics results/inference_timing_20261210/s2_reference_metrics.json --s2-manifest results/inference_timing_20261210/s2_run_manifest.json --out results/inference_timing_recheck_01
```

Linux shell（相同 GPU 條件下的執行範例；不是已驗證平台）：

```sh
python3.12 -m venv .venv-timing
.venv-timing/bin/python -m pip install --upgrade pip
```

完成上段所述的相符框架安裝後：

```sh
.venv-timing/bin/python -m pip install -r requirements-timing.txt
.venv-timing/bin/python -m pip check
.venv-timing/bin/python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
.venv-timing/bin/python -B -m src.benchmark_inference --data-root ../FactoryVision_DataSet/STUDENT_PUBLIC/classification --s2-evaluate results/inference_timing_20261210/s2_evaluate_reference.py --s2-metrics results/inference_timing_20261210/s2_reference_metrics.json --s2-manifest results/inference_timing_20261210/s2_run_manifest.json --out results/inference_timing_recheck_01
```

計時前應確認版本輸出為歷史紀錄的兩個 build，且裝置為 NVIDIA GeForce RTX 5090。
macOS 可依前文執行一般 Validation，但本 RTX 5090／CUDA 計時重現不適用。
輸出目錄必須尚未存在，再次重現請改為 recheck_02 等新名稱，保留原始結果。
本補充採 float32、eval、inference_mode，沒有重新訓練。延遲會受執行狀態影響，無法保證重跑得到完全相同的時間。
歷史 S2 紀錄未完整保存所有後端旗標，因此不宣稱全部旗標均已歷史核對。

### 驗證範圍

本版只修訂提交文件與新增獨立計時依賴檔，保留原始模型、分類結果、50 筆計時、計時程式與 S2 來源副本。
已進行封包、雜湊、依賴及指令靜態核對；未進行全新環境的網路安裝、重新訓練或重新計時，不宣稱已完成該類實測。
