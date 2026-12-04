"""Build a Stage 1 review report from measured outputs only."""

import json
import os
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak,
    KeepTogether,
)

from .data import CLASS_ORDER
from .model import ScratchCNN


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def score(value):
    return f"{value:.4f}"


def _figure(path: Path, width: float):
    image = Image(str(path))
    ratio = width / image.imageWidth
    image.drawWidth = width
    image.drawHeight = image.imageHeight * ratio
    return image


def _table(rows, widths=None):
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f8")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


def build_report(stage_root: Path, leader_id: str | None = None):
    stage_root = Path(stage_root)
    results = stage_root / "results"
    config = read_json(stage_root / "config.json")
    final = read_json(results / "final_validation.json")["metrics"]
    runs = {run: read_json(results / run / "metrics.json")
            for run in ("S1-T", "S1-E1", "S1-E2", "S1-E3", "S1-E4")}
    for run, metrics in runs.items():
        if metrics["samples"] != 270:
            raise ValueError(f"{run}: incomplete validation results")
    if final["samples"] != 270 or final["checkpoint_run_id"] != config["run_id"]:
        raise ValueError("Final reloaded checkpoint and config do not match")
    from .plots import make_figures
    make_figures(results)

    font_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    required_fonts = {"Kaiu": "kaiu.ttf", "TimesNR": "times.ttf", "TimesNRBold": "timesbd.ttf"}
    for name, filename in required_fonts.items():
        font_path = font_dir / filename
        if not font_path.is_file():
            raise FileNotFoundError(f"Report font is unavailable: {font_path}")
        pdfmetrics.registerFont(TTFont(name, str(font_path)))
    stylesheet = getSampleStyleSheet()
    stylesheet.add(ParagraphStyle(name="TitleFV", fontName="TimesNRBold", fontSize=22,
                                  leading=27, spaceAfter=16, textColor=colors.HexColor("#17365d")))
    stylesheet.add(ParagraphStyle(name="HeadFV", fontName="TimesNRBold", fontSize=14,
                                  leading=18, spaceBefore=8, spaceAfter=9,
                                  textColor=colors.HexColor("#17365d")))
    stylesheet.add(ParagraphStyle(name="BodyFV", fontName="TimesNR", fontSize=9.4,
                                  leading=14.5, spaceAfter=9))
    stylesheet.add(ParagraphStyle(name="ChineseFV", fontName="Kaiu", fontSize=12,
                                  leading=19, spaceAfter=8))
    stylesheet.add(ParagraphStyle(name="SmallFV", fontName="TimesNR", fontSize=8,
                                  leading=11, spaceAfter=6))
    stylesheet.add(ParagraphStyle(name="CenterFV", fontName="TimesNR", fontSize=11,
                                  leading=16, alignment=TA_CENTER, spaceAfter=7))
    P = lambda text, style="BodyFV": Paragraph(
        text.replace("→", " to ").replace("×", "x").replace("±", "+/-"), stylesheet[style]
    )
    story = []
    story += [Spacer(1, 90), P("FactoryVision", "TitleFV"),
              P("Stage 1 | Traditional Baseline and Improved CNN", "HeadFV"),
              Spacer(1, 26), P("Team08 | Public Validation report", "CenterFV"),
              P(f"組長：高群軒　學號：{leader_id or '待補'}", "ChineseFV"),
              P("組員：李易軒　學號：5115056026", "ChineseFV"),
              Spacer(1, 25),
              P("Review copy. The group leader's student ID must be completed before submission." if not leader_id
                else "Submission candidate; verify the archive and course portal before upload.", "SmallFV"),
              P("All reported scores use the 270-image teacher-supplied Public Validation split. No hidden-test score is claimed.", "BodyFV"),
              PageBreak()]

    params = sum(p.numel() for p in ScratchCNN().parameters())
    story += [P("1. Task, data, and architecture", "HeadFV"),
              P("The task is six-class steel surface defect classification. The supplied classification train split has 1,260 images (210 per class); validation has 270 (45 per class). The fixed order is "
                + ", ".join(CLASS_ORDER) + ". We never re-split the data. Seed 42 is used for all principal runs."),
              P("Traditional baseline: grayscale resize 64×64, flatten to 4,096 values, train-fitted StandardScaler, train-fitted randomized PCA (100 components), then RBF SVM (C=10, gamma=scale). Only train images fit scaler, PCA and SVM."),
              P(f"Original CNN ({params:,} parameters, trained from scratch): 1×200×200 input → Conv 3×3/16 + ReLU + MaxPool 2×2 (16×100×100) → Conv 3×3/32 + ReLU + MaxPool (32×50×50) → Conv 3×3/64 + ReLU + MaxPool (64×25×25) → AvgPool 5×5 (64×5×5) → Flatten (1,600) → Linear 128 + ReLU → Linear 6. All convolutions use stride 1 and padding 1."),
              P("Baseline preprocessing is only resize to 200×200, tensor conversion, and normalization (mean=0.5, std=0.5). No pretrained weights, batch normalization, regularization, scheduler, label smoothing or early stopping are used. The CNN uses Adam (lr=0.001, weight decay=0), batch 32 and 20 epochs. Each run selects the earliest epoch with maximal Public Validation Macro F1."),
              P("Improvement A is dropout p=0.3 after the 128-unit hidden layer. Improvement B is one augmentation pipeline on training only: horizontal flip p=0.5, vertical flip p=0.5, and uniform rotation within ±10°. Flip and rotation count as one method. The validation pipeline has neither dropout in active mode nor random augmentation."),
              PageBreak()]

    traditional = runs["S1-T"]
    story += [P("2. Traditional baseline (S1-T)", "HeadFV"),
              P("PCA reduces the standardized pixel feature space to 100 dimensions; the RBF SVM classifies using a nonlinear boundary. These hyperparameters were fixed before the five-run comparison."),
              _table([["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"],
                      [score(traditional[k]) for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")]],
                     [105, 120, 115, 100]), Spacer(1, 15),
              _figure(results / "S1-T" / "confusion_matrix.png", 400),
              P("Figure: S1-T Public Validation confusion matrix. Rows are true classes; columns are predicted classes.", "SmallFV"),
              PageBreak()]

    story += [P("3. Four-run CNN ablation", "HeadFV"),
              P("E1 is the unchanged baseline CNN. E2 changes only dropout; E3 changes only the augmentation pipeline; E4 enables both. The network weights are freshly initialized from the same seed for each run. The data-order generator, optimizer, epoch budget and selection rule are held constant."),
              _table([["Run", "A: Dropout", "B: Augment", "Accuracy", "Macro P", "Macro R", "Macro F1"]] + [
                  [run, "On" if run in ("S1-E2", "S1-E4") else "Off",
                   "On" if run in ("S1-E3", "S1-E4") else "Off",
                   score(runs[run]["accuracy"]), score(runs[run]["macro_precision"]),
                   score(runs[run]["macro_recall"]), score(runs[run]["macro_f1"])]
                  for run in ("S1-E1", "S1-E2", "S1-E3", "S1-E4")],
                  [58, 76, 76, 64, 66, 66, 70]), Spacer(1, 16)]
    baseline = runs["S1-E1"]["macro_f1"]
    for run, label in (("S1-E2", "Dropout alone"), ("S1-E3", "Augmentation alone"),
                       ("S1-E4", "Both methods")):
        delta = runs[run]["macro_f1"] - baseline
        story.append(P(f"{label} ({run}) changes Macro F1 by {delta:+.4f} relative to E1."))
    story += [P("The differences are descriptive for one seed and one fixed public split; they are not evidence of statistical significance. A higher score on this validation set does not establish hidden-test performance."), PageBreak()]

    for run in ("S1-E1", "S1-E2", "S1-E3", "S1-E4"):
        history = read_json(results / run / "history.json")
        selection = read_json(results / run / "selection.json")
        gap = history[-1]["train_macro_f1"] - history[-1]["validation_macro_f1"]
        story += [P(f"4. {run} evidence", "HeadFV"),
                  P(f"Best selected epoch: {selection['best_epoch']}. Public Validation Accuracy {score(runs[run]['accuracy'])}, Macro Precision {score(runs[run]['macro_precision'])}, Macro Recall {score(runs[run]['macro_recall'])}, Macro F1 {score(runs[run]['macro_f1'])}. At the final epoch, train Macro F1 minus validation Macro F1 is {gap:+.4f}. A positive gap can indicate poorer generalization, but this curve alone does not prove its cause."),
                  _figure(results / run / "curves.png", 465),
                  _figure(results / run / "confusion_matrix.png", 345),
                  P("Top: training/validation loss and Macro F1 by epoch. Bottom: best checkpoint Public Validation confusion matrix (true rows, predicted columns).", "SmallFV"),
                  PageBreak()]

    winner = config["run_id"]
    selected = runs[winner]["macro_f1"]
    baseline_delta = selected - baseline
    predictions = read_json(results / winner / "predictions.json")
    errors = [item for item in predictions if item["true"] != item["pred"]]
    story += [P("5. Final Improved CNN and interpretation", "HeadFV"),
              P(f"The selected improved candidate is {winner}, the highest Public Validation Macro F1 among E2–E4 (tie broken by experiment order). Its Macro F1 is {selected:.4f}, a {baseline_delta:+.4f} difference from E1. "
                + ("This improvement exceeds E1 on this validation set." if baseline_delta > 0
                   else "No improved run exceeded E1 on this validation set; the final model is still labeled as an improved-method candidate and the negative result is retained.")),
              P(f"The final file stage1_model.pth was copied from {winner}'s selected epoch, then reloaded with strict weight matching. Re-evaluation on all {final['samples']} validation images gives Accuracy {score(final['accuracy'])}, Macro Precision {score(final['macro_precision'])}, Macro Recall {score(final['macro_recall'])}, and Macro F1 {score(final['macro_f1'])}."),
              P(f"S1-T Macro F1 is {score(traditional['macro_f1'])}; the selected CNN's difference is {selected - traditional['macro_f1']:+.4f}. The methods differ in representation and optimization, so this single result is a controlled classroom comparison rather than a universal ranking."),
              P("Selected-model error examples (image ID, true → predicted): " + (
                  "; ".join(f"{item['image_id']}: {CLASS_ORDER[item['true']]} → {CLASS_ORDER[item['pred']]}"
                            for item in errors[:6]) if errors else "none on Public Validation") + "."),
              P("Engineering cost: the PCA+SVM model requires a feature-fit step and a separate classifier; the CNN requires repeated gradient updates and a GPU for practical full training. The CNN has "
                + f"{params:,} trainable parameters in every run, while dropout changes training behavior without changing parameter count. Checkpoint size is measured from the final file, not inferred from parameter count: "
                + f"{(stage_root / 'stage1_model.pth').stat().st_size / 1_000_000:.2f} MB."),
              P("Limitations: only one seed was used; selection used the same public validation set reported here; the teacher-supplied split contains a known duplicated image pair, which was preserved rather than silently removed. No hidden-set score or deployment latency is claimed."),
              P("Source trace: each CNN run's config.json, history.json, metrics.json, predictions.json, best.pth and figures live under results/. S1-T has its own config.json, metrics.json, predictions.json and pca_svm.joblib. The final model's metadata, root config.json, and results/final_validation.json identify the same run and epoch. The dataset audit and full assignment spec are stored in docs/superpowers/ outside this Stage 1 folder."),
              ]

    target = stage_root / "stage1_report.pdf"
    document = SimpleDocTemplate(str(target), pagesize=A4, rightMargin=45, leftMargin=45,
                                 topMargin=48, bottomMargin=48)

    def page_footer(canvas, doc):
        canvas.setFont("TimesNR", 8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(45, 28, "FactoryVision | Team08 | Stage 1 | Public Validation")
        canvas.drawRightString(A4[0] - 45, 28, str(doc.page))

    document.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    return target


if __name__ == "__main__":
    build_report(Path.cwd())
