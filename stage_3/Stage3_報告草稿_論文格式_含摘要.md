<div lang="zh-Hant" style="max-width:54rem; margin:0 auto; overflow-wrap:break-word;">

<header style="text-align:center;" align="center">
<h1>FactoryVision Stage 3｜鋼材表面瑕疵偵測</h1>
<p>iLearning 第 08 組（Team08）<br />組員　群軒、易軒</p>
</header>

<section aria-labelledby="abstract">
<h2 id="abstract">摘要</h2>
<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">本研究探討以物件偵測辨識鋼材表面六類瑕疵及其位置，使用在 COCO 上預訓練的 YOLO11n，於 FactoryVision 的 1,260 張訓練影像上微調，並以 270 張驗證影像評估。模型在驗證集上取得 mAP@0.5 為 0.7649。八組候選信心門檻中，0.30 的 F1 最高，為 0.7292，此時 Precision 為 77.18%，Recall 為 69.11%。在 Apple M3 CPU 上，從影像解碼完成後開始計時，平均處理時間為 45.31 ms／張。641 個人工標註瑕疵中仍有 198 個漏檢，其中以龜裂和壓入氧化皮較多。綜合偵測表現與處理時間，本研究建議先將模型用於輔助人工檢測，並於實際產線驗證漏檢率與端到端處理時間，再評估自動化部署的可行性。</p>
</section>

<nav aria-label='目錄'>
<h2>目錄</h2>
<ul>
<li><a href="#s1">1. 問題與資料</a>
</li>
<li><a href="#s2">2. 模型與訓練方法</a>
</li>
<li><a href="#s3">3. 評估方法與結果</a>
<ul>
<li><a href="#s3-1">3.1 訓練曲線與權重選擇</a></li>
<li><a href="#s3-2">3.2 正式評估與信心門檻選擇</a></li>
<li><a href="#s3-3">3.3 驗證結果與圖表</a></li>
</ul>
</li>
<li><a href="#s4">4. 核心實驗比較｜信心門檻</a>
</li>
<li><a href="#s5">5. 視覺化與錯誤分析</a>
<ul>
<li><a href="#s5-1">5.1 模型偵測結果範例</a></li>
<li><a href="#s5-2">5.2 漏檢分布與錯誤分析</a></li>
</ul>
</li>
<li><a href="#s6">6. 結論與部署評估</a>
</li>
<li><a href="#references">參考文獻</a></li>
</ul>
</nav>

<h2 id="s1">1. 問題與資料</h2>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">Stage 3 的目標是在辨識鋼材表面瑕疵種類的基礎上，進一步定位瑕疵。為了同時取得瑕疵的類別與位置，本階段採用物件偵測方法。實驗使用課程指定的 FactoryVision 資料集，包含六類瑕疵，分別為 <code>crazing</code>、<code>inclusion</code>、<code>patches</code>、<code>pitted_surface</code>、<code>rolled_in_scale</code> 和 <code>scratches</code>。資料依課程提供的固定切分，分成 1,260 張訓練影像與 270 張驗證影像 <a href="#ref-1">[1]</a>。</p>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">每張原始影像都搭配同名的人工標註檔（Ground Truth TXT），記錄影像中各個瑕疵的類別 ID，以及 YOLO 格式的正規化邊界框中心座標、寬與高。各類別 ID 如下表所示。</p>

<div style="overflow-x:auto; margin:1.35em auto;">
<table id="table-1" align="center" style="margin:0 auto; border-collapse:collapse; font-size:0.95em;">
<caption style="caption-side:bottom; text-align:center; padding-top:0.6em;">表 1　FactoryVision 資料集的瑕疵類別與標註 ID。</caption>
<thead><tr><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">類別 ID</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">標註名稱</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">中文說明</th></tr></thead>
<tbody>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">crazing</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">龜裂</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">1</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">inclusion</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">夾雜</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">2</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">patches</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">斑塊</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">3</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">pitted_surface</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">麻點</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">4</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">rolled_in_scale</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">壓入氧化皮</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">5</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">scratches</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">刮痕</td></tr>
</tbody>
</table>
</div>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">訓練時，我們使用訓練影像與對應標註，讓模型學習判斷瑕疵類別並預測位置。驗證時，將模型輸出的預測框與人工標註比對，評估模型辨識和定位瑕疵的表現。預測結果也可畫回原圖，方便檢視模型找到了哪些瑕疵。</p>

<figure id="fig-1" align="center" style="text-align:center; margin:1.4em auto;">
<img src="figures/annotation/VAL_0001.png" alt="圖 1　VAL_0001 的人工框" style="max-width:100%; height:auto; display:block; margin:0 auto;" />
<figcaption style="text-align:center; margin:0.6em auto 0;">圖 1　驗證影像 VAL_0001 的人工標註範例。兩個綠框分別標示同一張原圖上方與下方的龜裂（crazing）。</figcaption>
</figure>

<h2 id="s2">2. 模型與訓練方法</h2>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">考量本實驗使用 CPU 進行訓練與推論，我們優先考慮 nano 級的輕量偵測模型。根據 Ultralytics 公布的 COCO 偵測基準，YOLO11n 相較於同為 nano 版的 YOLOv8n，參數量由 320 萬降至 260 萬，mAP@0.5:0.95 由 37.3% 提升至 39.5%。基於這項模型規模與偵測表現的比較，本實驗選用 YOLO11n 進行微調，並在 FactoryVision 驗證集上量測瑕疵偵測表現與 CPU 推論時間。 <a href="#ref-2">[2]</a><a href="#ref-3">[3]</a></p>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">YOLO11n 是單階段物件偵測器，可在一次前向運算中，對同一張影像預測多個瑕疵的位置與類別。模型先透過骨幹網路（Backbone）從影像提取紋理與形狀特徵，再由特徵融合網路（Neck）結合不同解析度的特徵，讓偵測頭能利用這些資訊辨識不同大小的瑕疵。偵測頭（Detection Head）分別預測類別分數與邊界框位置。推論時，程式依信心分數門檻過濾低分預測，再用非極大值抑制（NMS）減少重疊的預測框，最後輸出各瑕疵的類別、邊界框座標與信心分數 <a href="#ref-2">[2]</a>。</p>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">微調時，我們載入 Ultralytics 在 COCO 上預訓練的公開權重 <code>yolo11n.pt</code>，利用模型已學到的通用影像特徵，再用 FactoryVision 的六類瑕疵與人工標註框更新模型權重。每個 epoch 中，模型依訓練影像產生預測，程式根據類別與邊界框的預測誤差計算分類損失、框回歸損失及分布焦點損失（DFL），並透過反向傳播更新權重。每輪訓練結束後，程式使用固定的 270 張驗證影像計算偵測指標，驗證過程中權重維持固定。本次使用 CPU 訓練，輸入尺寸設定為 640 × 640，批次大小為 8，隨機種子為 42，早停的等待輪數設為 15，實際完成 50 個 epoch <a href="#ref-4">[4]</a>。</p>

<div style="overflow-x:auto; margin:1.35em auto;">
<table id="table-2" align="center" style="margin:0 auto; border-collapse:collapse; font-size:0.95em;">
<caption style="caption-side:bottom; text-align:center; padding-top:0.6em;">表 2　YOLO11n 正式訓練設定與執行環境。</caption>
<thead><tr><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">訓練設定</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">實際值</th></tr></thead>
<tbody>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">影像輸入尺寸</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">640 × 640</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">訓練 batch size</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">8</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">訓練輪數</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">50 epochs</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">Early stopping patience</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">15</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">Random seed</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">42</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">裝置</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">Apple M3 CPU</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">執行環境</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">Python 3.12.14、PyTorch 2.15.0、Torchvision 0.29.2、Ultralytics 8.4.220</td></tr>
</tbody>
</table>
</div>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">我們以驗證集的 <code>mAP@0.5:0.95</code> 作為權重選取依據。這項指標涵蓋多個 IoU 門檻，可比較模型在不同定位精度要求下的整體表現。第 46 個 epoch 的 <code>mAP@0.5</code> 最高，第 47 個 epoch 則在選取指標 <code>mAP@0.5:0.95</code> 達到全程最高值 <strong>0.45542</strong>。因此，我們將第 47 個 epoch 的權重保存為 <code>stage3_model.pt</code>，供後續完整驗證、信心門檻比較及錯誤分析使用。融合後的模型約有 260 萬個參數，checkpoint 大小為 5.54 MB（5,535,121 bytes）。</p>

<div style="overflow-x:auto; margin:1.35em auto;">
<table id="table-3" align="center" style="margin:0 auto; border-collapse:collapse; font-size:0.95em;">
<caption style="caption-side:bottom; text-align:center; padding-top:0.6em;">表 3　代表性訓練輪次的驗證結果。</caption>
<thead><tr><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">Epoch</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">驗證 mAP@0.5</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">驗證 mAP@0.5:0.95</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">說明</th></tr></thead>
<tbody>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">46</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.76850</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.45225</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">mAP@0.5 最高</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;"><strong>47</strong></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;"><strong>0.76497</strong></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;"><strong>0.45542</strong></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;"><strong>mAP@0.5:0.95 最高，選為最終模型</strong></td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">50</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.76194</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.45471</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">最後一輪</td></tr>
</tbody>
</table>
</div>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">表中數值來自各輪訓練結束後的驗證紀錄 <a href="#ref-4">[4]</a>。載入最終權重後重跑完整驗證集的結果，列於下一節「評估方法與結果」。</p>

<h2 id="s3">3. 評估方法與結果</h2>

<h3 id="s3-1">3.1 訓練曲線與權重選擇</h3>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">訓練期間，我們記錄訓練集與驗證集的框回歸損失、分類損失與分布焦點損失（DFL），並在每輪訓練結束後計算驗證集的 Precision、Recall、mAP@0.5 與 mAP@0.5:0.95。從訓練曲線可見，三項損失整體下降，驗證集 mAP@0.5:0.95 也從第 1 輪的 0.11806 提升至第 47 輪的 0.45542。第 47 輪在這項指標上取得 50 輪中的最高值，因此採用該輪權重進行後續評估。</p>

<figure id="fig-2" align="center" style="text-align:center; margin:1.4em auto;">
<img src="figures/training/results.png" alt="圖 2　YOLO11n 訓練與驗證曲線" width="760" style="max-width:100%; height:auto; display:block; margin:0 auto;" />
<figcaption style="text-align:center; margin:0.6em auto 0;">圖 2　50 輪訓練的損失與驗證指標變化。</figcaption>
</figure>

<h3 id="s3-2">3.2 正式評估與信心門檻選擇</h3>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">選定權重後，我們重新載入模型，在同一批 270 張驗證影像上進行推論與計分，過程中固定模型權重。計算 mAP@0.5 時，使用 IoU 0.50 比對預測框與人工標註框，並以 0.001 作為收集候選預測的信心分數下限，用來建立六類瑕疵的 Precision–Recall 曲線。分別計算六類的 AP 後取平均，得到 <strong>mAP@0.5 為 0.7649</strong> <a href="#ref-5">[5]</a>。</p>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">比較信心門檻時，我們沿用 Ultralytics 驗證模式的預設 NMS IoU 0.70，在各組評估中固定預測框的去重條件，再測試從 0.15 到 0.50、每隔 0.05 的八個候選門檻。篩選後，預測框須與人工標註框屬於同一類別、IoU 至少為 0.50，並成功一對一配對，才計為一次正確偵測。</p>

<div style="overflow-x:auto; margin:1.35em auto;">
<table id="table-4" align="center" style="margin:0 auto; border-collapse:collapse; font-size:0.95em;">
<caption style="caption-side:bottom; text-align:center; padding-top:0.6em;">表 4　正式評估的 IoU、NMS 與信心門檻設定。</caption>
<thead><tr><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">設定</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">值</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">作用</th></tr></thead>
<tbody>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">評估配對 IoU</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">≥ 0.50</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">IoU 是兩框交集面積除以聯集面積。預測與人工框同類別且 IoU 達到門檻，才可一對一配對為 TP。</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">NMS IoU</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">0.70</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">比較同類別的預測框。若預測框重疊過高，NMS 保留較高分框並抑制較低分框，減少重複偵測。門檻沿用 Ultralytics 驗證設定，於各組比較中固定。</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">Confidence threshold</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">最終 0.30</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">篩除分數低於門檻的預測。以八組候選門檻中 F1 最高者作為報告的操作點。</td></tr>
</tbody>
</table>
</div>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">提高信心門檻會濾掉部分誤報，也可能濾掉信心分數較低的正確預測。為同時考量誤報與漏檢，本實驗以 Precision 和 Recall 的調和平均 F1 作為選擇依據。每個門檻先彙總六類的正確偵測、誤報與漏檢，再計算整體 F1。八個候選值中，<strong>0.30 的 F1 最高（0.7292）</strong>，因此用於後續的預測對照、錯誤分析與推論計時。</p>

<h3 id="s3-3">3.3 驗證結果與圖表</h3>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">在信心門檻 0.30 下，模型保留 574 個預測框，其中 443 個成功配對，Precision 為 <strong>77.18%</strong>。驗證集共有 641 個人工標註瑕疵，模型找出其中 443 個，Recall 為 <strong>69.11%</strong>，仍有 198 個瑕疵漏檢 <a href="#ref-5">[5]</a>。</p>

<div style="overflow-x:auto; margin:1.35em auto;">
<table id="table-5" align="center" style="margin:0 auto; border-collapse:collapse; font-size:0.95em;">
<caption style="caption-side:bottom; text-align:center; padding-top:0.6em;">表 5　最終權重在 270 張驗證影像上的評估結果。</caption>
<thead><tr><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">指標</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">結果</th></tr></thead>
<tbody>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">驗證影像數</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">270 張</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">mAP@0.5</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.7649</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">選用的信心門檻</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.30</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">Precision</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">77.18%</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">Recall</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">69.11%</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">F1</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.7292</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">正確偵測／誤報／漏檢</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">443／131／198</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">CPU 平均推論時間</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">45.31 ms／張</td></tr>
</tbody>
</table>
</div>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">推論時間以 Apple M3 CPU 測量，輸入設定為 640 × 640，每次處理一張影像（batch size = 1）。先以 5 張影像暖機，再逐張計時完整的 270 張驗證影像。每次計時自影像解碼完成後開始，包含影像前處理、模型推論、NMS 等後處理，以及將預測結果取回 CPU 的時間 <a href="#ref-5">[5]</a>。</p>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">下列四張曲線是 Ultralytics 載入最佳權重驗證後產生的圖。從 PR 曲線可見，斑塊（patches）的 AP@0.5 最高（0.960），龜裂（crazing）最低（0.463），顯示整體 mAP 底下仍有明顯的類別差異。其餘三張圖呈現信心門檻對 Precision、Recall 與 F1 的影響。</p>

<figure id="fig-3" align="center" style="text-align:center; margin:1.4em auto;">
<img src="figures/training/BoxPR_curve.png" alt="圖 3　Box Precision–Recall curve" width="760" style="max-width:100%; height:auto; display:block; margin:0 auto;" />
<figcaption style="text-align:center; margin:0.6em auto 0;">圖 3　Precision–Recall 曲線。橫軸為 Recall，縱軸為 Precision，圖例列出各類別的 AP@0.5。</figcaption>
</figure>

<figure id="fig-4" align="center" style="text-align:center; margin:1.4em auto;">
<img src="figures/training/BoxP_curve.png" alt="圖 4　Box Precision–Confidence curve" width="760" style="max-width:100%; height:auto; display:block; margin:0 auto;" />
<figcaption style="text-align:center; margin:0.6em auto 0;">圖 4　Precision 與信心門檻。曲線顯示調整門檻後，保留的預測框中有多少比例判對。</figcaption>
</figure>

<figure id="fig-5" align="center" style="text-align:center; margin:1.4em auto;">
<img src="figures/training/BoxR_curve.png" alt="圖 5　Box Recall–Confidence curve" width="760" style="max-width:100%; height:auto; display:block; margin:0 auto;" />
<figcaption style="text-align:center; margin:0.6em auto 0;">圖 5　Recall 與信心門檻。曲線顯示調整門檻後，人工標註的瑕疵有多少比例被找回。</figcaption>
</figure>

<figure id="fig-6" align="center" style="text-align:center; margin:1.4em auto;">
<img src="figures/training/BoxF1_curve.png" alt="圖 6　Box F1–Confidence curve" width="760" style="max-width:100%; height:auto; display:block; margin:0 auto;" />
<figcaption style="text-align:center; margin:0.6em auto 0;">圖 6　F1 與信心門檻。Ultralytics 先將各類 F1 平均，再平滑曲線，峰值約在 0.262。本文採用的 0.30 來自第 4 節的八組門檻比較，該比較先合計六類 TP、FP、FN 再計算 F1。</figcaption>
</figure>

<h2 id="s4">4. 核心實驗比較｜信心門檻</h2>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">本實驗在相同的模型權重、驗證集與 NMS 設定下，比較 0.15 至 0.50、每隔 0.05 的八個信心門檻。我們先以 0.15 收集套用 NMS 後的預測框，再依各組門檻篩選，逐組與人工框重新配對。結果顯示，隨著門檻提高，誤報（FP）逐步減少，漏檢（FN）則逐步增加。門檻為 0.15 時，模型有 383 個誤報與 136 個漏檢。門檻提高到 0.50 時，誤報降至 41 個，漏檢則增至 289 個 <a href="#ref-5">[5]</a>。</p>

<div style="overflow-x:auto; margin:1.35em auto;">
<table id="table-6" align="center" style="margin:0 auto; border-collapse:collapse; font-size:0.95em;">
<caption style="caption-side:bottom; text-align:center; padding-top:0.6em;">表 6　八個信心門檻在同一驗證集上的比較。</caption>
<thead><tr><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">信心門檻</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">TP</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">FP</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">FN</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">Precision</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">Recall</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">F1</th></tr></thead>
<tbody>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.15</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">505</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">383</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">136</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">56.87%</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">78.78%</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.6606</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.20</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">481</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">273</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">160</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">63.79%</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">75.04%</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.6896</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.25</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">457</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">198</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">184</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">69.77%</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">71.29%</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.7052</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;"><strong>0.30</strong></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;"><strong>443</strong></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;"><strong>131</strong></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;"><strong>198</strong></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;"><strong>77.18%</strong></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;"><strong>69.11%</strong></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;"><strong>0.7292</strong></td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.35</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">418</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">101</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">223</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">80.54%</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">65.21%</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.7207</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.40</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">404</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">71</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">237</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">85.05%</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">63.03%</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.7240</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.45</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">382</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">52</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">259</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">88.02%</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">59.59%</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.7107</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.50</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">352</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">41</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">289</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">89.57%</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">54.91%</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">0.6809</td></tr>
</tbody>
</table>
</div>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">為同時考量誤報與漏檢，本實驗以 Precision 和 Recall 的調和平均 F1 作為門檻選擇依據。八個候選值中，0.30 的 F1 最高（0.7292），略高於次高的 0.40（0.7240）。相較於 0.40，採用 0.30 多找回 39 個瑕疵，同時多出 60 個誤報。依照本實驗的選擇規則，我們採用 0.30 進行後續分析。</p>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">在 0.30 的門檻下，641 個人工標註瑕疵中仍有 198 個漏檢。下一節將透過人工標註與預測框的對照，檢視模型在哪些情況下容易漏檢、誤報或定位偏差。</p>

<h2 id="s5">5. 視覺化與錯誤分析</h2>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">本節以驗證影像對照人工標註與模型預測，並透過個別案例分析漏檢、誤報與定位偏差。所有預測圖均使用最終權重與信心門檻 0.30。</p>

<h3 id="s5-1">5.1 模型偵測結果範例</h3>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">以下展示 10 張驗證影像。<code>VAL_0001</code> 與 <code>VAL_0217</code> 的預測框出現重疊。<code>VAL_0028</code> 與 <code>VAL_0190</code> 都有一處位於影像下方的人工標註未被偵測到。<code>VAL_0109</code> 的右上方預測框與人工標註範圍略有差異，但仍符合本實驗的配對條件，因此計為正確偵測。</p>

<figure id="fig-7" align="center" style="text-align:center; margin:1.4em auto;">
<div style="display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:0.95em;">
<figure style="margin:0; min-width:0;"><img src="figures/examples/VAL_0001.png" alt="VAL_0001 的人工框與預測框" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 7(a)　VAL_0001</figcaption></figure>
<figure style="margin:0; min-width:0;"><img src="figures/examples/VAL_0028.png" alt="VAL_0028 的人工框與預測框" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 7(b)　VAL_0028</figcaption></figure>
<figure style="margin:0; min-width:0;"><img src="figures/examples/VAL_0055.png" alt="VAL_0055 的人工框與預測框" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 7(c)　VAL_0055</figcaption></figure>
<figure style="margin:0; min-width:0;"><img src="figures/examples/VAL_0082.png" alt="VAL_0082 的人工框與預測框" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 7(d)　VAL_0082</figcaption></figure>
<figure style="margin:0; min-width:0;"><img src="figures/examples/VAL_0109.png" alt="VAL_0109 的人工框與預測框" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 7(e)　VAL_0109</figcaption></figure>
<figure style="margin:0; min-width:0;"><img src="figures/examples/VAL_0136.png" alt="VAL_0136 的人工框與預測框" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 7(f)　VAL_0136</figcaption></figure>
<figure style="margin:0; min-width:0;"><img src="figures/examples/VAL_0163.png" alt="VAL_0163 的人工框與預測框" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 7(g)　VAL_0163</figcaption></figure>
<figure style="margin:0; min-width:0;"><img src="figures/examples/VAL_0190.png" alt="VAL_0190 的人工框與預測框" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 7(h)　VAL_0190</figcaption></figure>
<figure style="margin:0; min-width:0;"><img src="figures/examples/VAL_0217.png" alt="VAL_0217 的人工框與預測框" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 7(i)　VAL_0217</figcaption></figure>
<figure style="margin:0; min-width:0;"><img src="figures/examples/VAL_0244.png" alt="VAL_0244 的人工框與預測框" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 7(j)　VAL_0244</figcaption></figure>
</div>
<figcaption style="text-align:center; margin:0.65em auto 0;">圖 7　10 張驗證影像的人工標註與模型預測對照。左側綠框為人工標註，右側橘框為 YOLO11n 在信心門檻 0.30 下的預測，框旁數值為信心分數。</figcaption>
</figure>

<h3 id="s5-2">5.2 漏檢分布與錯誤分析</h3>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">按類別統計後，漏檢最多的是龜裂（68／102），其次是壓入氧化皮（50／93）。兩類合計占 198 個漏檢中的 118 個。下表以各類別的人工標註框數為分母計算漏檢率 <a href="#ref-6">[6]</a>。</p>

<div style="overflow-x:auto; margin:1.35em auto;">
<table id="table-7" align="center" style="margin:0 auto; border-collapse:collapse; font-size:0.95em;">
<caption style="caption-side:bottom; text-align:center; padding-top:0.6em;">表 7　信心門檻 0.30 下各瑕疵類別的漏檢統計。</caption>
<thead><tr><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">類別</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">人工標註框</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">漏檢</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">漏檢率</th></tr></thead>
<tbody>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">龜裂（crazing）</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">102</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">68</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">66.7%</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">夾雜（inclusion）</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">149</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">45</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">30.2%</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">斑塊（patches）</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">152</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">13</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">8.6%</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">麻點（pitted_surface）</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">66</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">15</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">22.7%</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">壓入氧化皮（rolled_in_scale）</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">93</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">50</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">53.8%</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">刮痕（scratches）</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">79</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">7</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;">8.9%</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;"><strong>合計</strong></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;"><strong>641</strong></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;"><strong>198</strong></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:right; vertical-align:top;"><strong>30.9%</strong></td></tr>
</tbody>
</table>
</div>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">我們選取六張驗證影像，檢視不同的錯誤情形。預測框須與同類人工標註框達到 IoU 0.50，且成功一對一配對，才算正確偵測。未配對的人工標註計為漏檢（FN），未配對的預測計為誤報（FP）。其中，與同類標註有重疊、但最大 IoU 低於 0.50 的預測框，另標記為定位偏差，並計入 FP <a href="#ref-6">[6]</a>。</p>

<div style="overflow-x:auto; margin:1.35em auto;">
<table id="table-8" align="center" style="margin:0 auto; border-collapse:collapse; font-size:0.95em;">
<caption style="caption-side:bottom; text-align:center; padding-top:0.6em;">表 8　信心門檻 0.30 下六個代表性錯誤案例的判定。</caption>
<thead><tr><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">影像</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">瑕疵類別</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">主要錯誤類型</th><th scope="col" style="border-block:1px solid currentColor; padding:0.42em 0.65em; text-align:center;">觀察與判定</th></tr></thead>
<tbody>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;"><code>VAL_0023</code></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">龜裂（crazing）</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">誤報與漏檢</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">人工標註位於影像上方，模型卻在下方畫出信心分數為 0.693 的龜裂框。該預測與同類標註的 IoU 為 0，因此計為一個誤報，上方未配對的龜裂則計為一個漏檢。</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;"><code>VAL_0062</code></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">夾雜（inclusion）</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">漏檢</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">影像中共有八個夾雜標註，其中左側三個細小瑕疵未能配對。這三個標註框在原圖中僅寬 11 至 12 像素，均計為漏檢。</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;"><code>VAL_0120</code></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">斑塊（patches）</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">重複預測造成誤報</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">一個額外的預測框與同類標註的 IoU 達 0.867，但該標註已與另一個預測框成功配對。依一對一配對規則，多出的框計為誤報。</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;"><code>VAL_0179</code></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">麻點（pitted_surface）</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">定位偏差</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">模型以 0.812 的信心分數畫出幾乎覆蓋整張影像的麻點框。它與同類人工標註的最大 IoU 僅為 0.433，因此判定為定位偏差。</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;"><code>VAL_0223</code></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">壓入氧化皮（rolled_in_scale）</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">定位偏差與漏檢</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">一個較寬的預測框跨越右側兩處相鄰瑕疵，與同類標註的最大 IoU 為 0.493，略低於 0.50 的配對門檻。該框被標記為定位偏差，兩處未配對的人工標註均計為漏檢。</td></tr>
<tr><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;"><code>VAL_0227</code></td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">刮痕（scratches）</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">定位偏差與漏檢</td><td style="border-bottom:1px solid #b5b5b5; padding:0.35em 0.65em; text-align:left; vertical-align:top;">模型將右側長刮痕預測成兩個較短的框，兩框與該標註的 IoU 分別為 0.301 與 0.406。兩個預測框均未達配對門檻，因此被標記為定位偏差，整條長刮痕仍計為漏檢。</td></tr>
</tbody>
</table>
</div>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">從這六例可見，小型夾雜可能被漏掉，相鄰瑕疵有時會被圈進同一個過大的框，細長瑕疵也可能被切成數段。尺寸、紋理與背景相似程度是否普遍影響漏檢，仍需分組統計才能確認。</p>

<figure id="fig-8" align="center" style="text-align:center; margin:1.4em auto;">
<div style="display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:0.95em;">
<figure style="margin:0; min-width:0;"><img src="figures/failures/VAL_0023.png" alt="VAL_0023 誤報與漏檢" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 8(a)　VAL_0023｜上方漏檢、下方誤報</figcaption></figure>
<figure style="margin:0; min-width:0;"><img src="figures/failures/VAL_0062.png" alt="VAL_0062 夾雜漏檢" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 8(b)　VAL_0062｜左側細小瑕疵漏檢</figcaption></figure>
<figure style="margin:0; min-width:0;"><img src="figures/failures/VAL_0120.png" alt="VAL_0120 重複預測" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 8(c)　VAL_0120｜重複框計為誤報</figcaption></figure>
<figure style="margin:0; min-width:0;"><img src="figures/failures/VAL_0179.png" alt="VAL_0179 預測框過大" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 8(d)　VAL_0179｜麻點框範圍過大</figcaption></figure>
<figure style="margin:0; min-width:0;"><img src="figures/failures/VAL_0223.png" alt="VAL_0223 相鄰瑕疵被合框" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 8(e)　VAL_0223｜相鄰瑕疵被合框</figcaption></figure>
<figure style="margin:0; min-width:0;"><img src="figures/failures/VAL_0227.png" alt="VAL_0227 長刮痕被分成兩框" style="max-width:100%; height:auto; display:block; margin:0 auto;" /><figcaption style="text-align:center; margin-top:0.35em;">圖 8(f)　VAL_0227｜長刮痕被分成兩框</figcaption></figure>
</div>
<figcaption style="text-align:center; margin:0.65em auto 0;">圖 8　六張代表性錯誤案例。左側為人工標註，右側為信心門檻 0.30 下的模型預測。</figcaption>
</figure>

<h2 id="s6">6. 結論與部署評估</h2>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">本階段使用 YOLO11n 進行鋼材表面瑕疵偵測，模型可同時預測瑕疵類別與位置，在 270 張驗證影像上取得 <strong>mAP@0.5 為 0.7649</strong>。八組候選信心門檻中，<strong>0.30</strong> 的 F1 最高，為 0.7292。採用此門檻時，Precision 為 <strong>77.18%</strong>，Recall 為 <strong>69.11%</strong>。在 641 個人工標註的瑕疵中，模型偵測到 443 個，仍有 198 個漏檢，漏檢率約為 <strong>30.9%</strong>。</p>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">在 Apple M3 CPU 上，以 640 × 640 的輸入尺寸逐張推論，平均處理時間為 <strong>45.31 ms／張</strong>，換算約為每秒 22 張。計時包含影像前處理、模型推論與後處理，從影像解碼完成後開始。綜合處理速度與漏檢情況，若現在要在工廠試行，我們會把 YOLO11n 用於<strong>輔助人工檢測</strong>，由模型標出可疑區域供檢驗人員優先複查，並保留人工檢查流程。若要導入產線，仍需使用實際產線影像，依取像速率、端到端處理時間與可接受的漏檢率進行驗證，尤其要檢查本次較常漏檢的龜裂與壓入氧化皮。</p>

<p style="text-indent:2em; text-align:justify; text-justify:inter-ideograph; line-height:1.75; margin:0.6em 0;">後續可在相同資料切分與評估規則下，比較 YOLO11n 與較大型的偵測模型，觀察在相近誤報水準下，較大的模型能否減少漏檢。若有工作站可用，可先在同一台設備上比較各模型的準確度與延遲，再以實際部署設備量測選定模型，判斷所需的運算資源是否符合產線需求。較大的偵測器若能減少關鍵瑕疵的漏檢，且處理時間仍符合產線節拍，就值得進一步評估。</p>

<section aria-labelledby="references">
<h2 id="references">參考文獻</h2>
<p id="ref-1" style="padding-left:2.4em; text-indent:-2.4em; line-height:1.65;">[1] FactoryVision 課程團隊，《FactoryVision Final Project》，第 5、20–22、27 頁。<a href="../FactoryVision_Final_Project.pdf">課程作業說明</a></p>
<p id="ref-2" style="padding-left:2.4em; text-indent:-2.4em; line-height:1.65;">[2] Ultralytics, <em>Ultralytics YOLO11</em>, Performance Metrics, Detection (COCO). <a href="https://docs.ultralytics.com/models/yolo11/#performance-metrics">官方模型與基準表</a></p>
<p id="ref-3" style="padding-left:2.4em; text-indent:-2.4em; line-height:1.65;">[3] Ultralytics, <em>Explore Ultralytics YOLOv8</em>, Performance Metrics, Detection (COCO). <a href="https://docs.ultralytics.com/models/yolov8/#performance-metrics">官方模型與基準表</a></p>
<p id="ref-4" style="padding-left:2.4em; text-indent:-2.4em; line-height:1.65;">[4] FactoryVision 第 08 組，Stage 3 正式訓練紀錄。<a href="work/train/training.json">訓練設定</a>、<a href="work/train/ultralytics/results.csv">逐輪訓練與驗證指標</a></p>
<p id="ref-5" style="padding-left:2.4em; text-indent:-2.4em; line-height:1.65;">[5] FactoryVision 第 08 組，Stage 3 正式驗證與門檻比較。<a href="work/eval_sweep/metrics.json">驗證指標與時間</a>、<a href="work/eval_sweep/thresholds.csv">八組門檻的原始結果</a></p>
<p id="ref-6" style="padding-left:2.4em; text-indent:-2.4em; line-height:1.65;">[6] FactoryVision 第 08 組，Stage 3 信心門檻 0.30 的錯誤紀錄。<a href="work/eval_sweep/failure_candidates.json">定位偏差、誤報與漏檢</a></p>
</section>

</div>
