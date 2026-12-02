# Stage 1 草稿審閱版

本目錄為第 08 組 Stage 1 草稿，尚未完成正式繳交檢查，學號暫不調整。

- 最新修訂報告：Stage1_研究報告_14頁_詳述版.pdf。
- Team08_Stage1_review_2.zip 為目前的審閱封裝，內含修訂後的報告 PDF；正式繳交前仍須依教授規格重新命名與檢查。
- src/、config.json、results/ 及權重取自該審閱封裝。
- 從本目錄執行程式，資料集另放在 ../FactoryVision_DataSet/STUDENT_PUBLIC/classification，或透過 --data-root 指定。
- 以下保留原始執行說明；其中舊的本機資料夾名稱僅供歷史參考，執行時請依上述 repo 配置指定資料路徑。

---

# FactoryVision Stage 1

This folder contains the Stage 1 classification experiments. The final CNN is trained **from scratch**. No pretrained checkpoint is used.

## Environment

- Tested on Windows, Python 3.12.14, PyTorch 2.9.1+cu130, torchvision 0.24.1+cu130, NVIDIA GeForce RTX 5090.
- From the `stage1` directory, create a new environment with `python -m venv .venv` (Python 3.12). Activate it, then install the official CUDA wheels first:

```powershell
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

The exact versions used are in `requirements.txt`. CPU execution is supported for evaluation but the full training run will be much slower.

## Data layout

The provided dataset is external to this folder. In the reorganized project, both `stage1` and `FactoryVision_DataSet` are inside `我的部分`, so from this `stage1` directory, `../FactoryVision_DataSet/STUDENT_PUBLIC/classification` contains `train/<class>/*.png` and `validation/<class>/*.png`. The code reads only these classification folders. It requires the original six classes and the teacher's 1,260/270 split; it does not re-split or alter the data.

On this Windows computer, the existing virtual environment is at `../.venv`. From the project root, enter this folder with `Set-Location '.\我的部分\stage1'`; use `..\.venv\Scripts\python.exe` in place of `python` in the commands below. The directory move did not change the relative dataset path.

Fixed class order: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled_in_scale`, `scratches`. Images are grayscale 200×200, converted to a tensor and normalized using mean/std 0.5/0.5. Train augmentation is used only for E3/E4: independent horizontal and vertical flips (p=0.5 each), then random rotation within ±10 degrees. Validation is deterministic.

## Reproduce training

Run from the `stage1` directory. All four CNNs use 20 epochs, Adam lr=0.001, batch 32, weight decay 0 and seed 42. Each run begins from the same seeded random initialization. The best epoch maximizes validation Macro F1, with earlier epoch winning a tie. CUDA runs set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before importing torch; exact bitwise repeatability across devices is not guaranteed.

```powershell
python -m src.train --data-root ..\FactoryVision_DataSet\STUDENT_PUBLIC\classification --output-root results --run all --epochs 20
```

Individual runs use `--run S1-T`, `--run S1-E1`, `--run S1-E2`, `--run S1-E3`, or `--run S1-E4`. `S1-T` is train-fitted StandardScaler → PCA(100, randomized) → RBF SVM (C=10, gamma=scale) on resized 64×64 grayscale images. Each CNN run stores its config, every epoch's history, best checkpoint, public validation predictions and metrics in `results/<run_id>/`.

After all runs, the highest validation Macro F1 among E2–E4 is copied to `stage1_model.pth`; root `config.json` describes exactly that checkpoint. Run `python -m src.plots` to regenerate evidence figures from saved results.

To keep the original results intact, choose a new output directory for each rerun. From this `stage1` folder on the current computer:

```powershell
..\.venv\Scripts\python.exe -m src.train --data-root ..\FactoryVision_DataSet\STUDENT_PUBLIC\classification --output-root ..\tmp\stage1_rerun_new\results --run all --epochs 20
..\.venv\Scripts\python.exe -m src.evaluate --config ..\tmp\stage1_rerun_new\config.json --data-root ..\FactoryVision_DataSet\STUDENT_PUBLIC\classification --output ..\tmp\stage1_rerun_new\final_validation.json
```

Replace `stage1_rerun_new` with a fresh directory name on each run. The existing `../tmp/stage1_rerun_20261129` remains separate from the original `results`.

## Evaluate the final checkpoint

```powershell
python -m src.evaluate --config config.json --data-root ..\FactoryVision_DataSet\STUDENT_PUBLIC\classification --output results\final_validation.json
```

This command reloads `stage1_model.pth` from this directory with strict state-dict loading and evaluates all 270 public validation images. The report's scores are **Public Validation**, not hidden-test results. A known duplicate image across the teacher-supplied train/validation split remains in place; see the spec's data audit. Runs use deterministic settings where supported, but different hardware or libraries can still change floating-point results.

Measured Public Validation Macro F1: S1-T 0.770984, E1 0.955464, E2 0.948302, E3 0.924826, E4 0.936132. The final improved-method candidate is E2 (dropout only, epoch 17). It did **not** outperform the unchanged E1 baseline in this run. Reloading the final checkpoint produced the same E2 score.

## Submission status

The current `Team08` report and `Team08_Stage1_review_2.zip` are review copies because the group leader's student ID is missing. The review archive has passed layout, integrity, extracted training smoke, and clean-environment evaluation checks. Group member: 李易軒, 5115056026. Group leader: 高群軒. Add the leader's student ID to the PDF and rerun packaging checks before creating the formal `Team08_Stage1.zip`.
