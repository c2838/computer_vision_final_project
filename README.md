# FactoryVision Challenge｜Team08

中興大學電腦視覺期末專案。FactoryVision 以鋼材表面影像為輸入，研究如何辨識瑕疵種類及定位瑕疵。三個階段沿用課程的固定資料切分，共 1,260 張訓練影像與 270 張公開驗證影像。Stage 1、2 使用影像層級的分類標籤，Stage 3 使用帶有類別的邊界框標註。

## 專案階段

| 階段 | 實驗內容 | 正式交付模型 | 執行說明 |
| --- | --- | --- | --- |
| Stage 1｜分類基準與消融實驗 | 比較 PCA＋SVM 與自建 CNN，評估 Dropout、資料增強及兩者組合 | ScratchCNN＋Dropout | [Stage 1 README](Team08_Stage1/README.md) |
| Stage 2｜遷移學習 | 比較 ResNet18、DenseNet121 各自採用特徵擷取與全模型微調的表現 | ResNet18 全模型微調 | [Stage 2 README](Team08_Stage2/README.md) |
| Stage 3｜物件偵測 | 使用 COCO 預訓練權重微調 YOLO11n，評估瑕疵位置、信心門檻與錯誤案例 | YOLO11n，信心門檻 0.30 | [Stage 3 README](Team08_Stage3/README.md) |

[期末總報告](Team08_Final_Report.pdf)彙整三階段的實驗結果、錯誤分析和部署取捨。試行方案以 ResNet18 提供影像類別參考，並以 YOLO11n 標示可疑位置供人工複檢。

## 繳交檔案

第 08 組準備以下四份檔案。三個 Stage 各交一份 ZIP，總報告以獨立 PDF 繳交。上傳欄位依 iLearning 課程頁面說明。

| 檔案 | 內容 |
| --- | --- |
| [`Team08_Stage1.zip`](Team08_Stage1.zip) | Stage 1 報告、正式權重、設定與可重跑程式 |
| [`Team08_Stage2.zip`](https://media.githubusercontent.com/media/c2838/computer_vision_final_project/9109560c8dfc98780b244bbe8efe64ff648a2a62/Team08_Stage2.zip) | Stage 2 報告、正式權重、設定與可重跑程式。此連結下載實際 ZIP |
| [`Team08_Stage3.zip`](Team08_Stage3.zip) | Stage 3 報告、正式權重、設定與可重跑程式 |
| [`Team08_Final_Report.pdf`](Team08_Final_Report.pdf) | 期末總報告 |

- 每份 Stage ZIP 解壓後應直接看到對應的 `Team08_Stage1/`、`Team08_Stage2/` 或 `Team08_Stage3/` 根目錄。該目錄內含該階段的報告、checkpoint、`config.json`、`README.md`、`requirements.txt` 與 `src/`。Stage ZIP 上限為 1 GB。
- Stage 2 ZIP 由 Git LFS 管理。若下載後檔案只有 133 bytes，請使用上方連結取得約 42.94 MB 的實際 ZIP，並保留繳交檔名 `Team08_Stage2.zip`。
- 需要重跑時，請另行準備助教提供的資料集，解壓對應的 Stage ZIP，依該階段 README 設定環境與資料路徑，再執行驗證。

[課程作業規範](FactoryVision_Final_Project.pdf)
