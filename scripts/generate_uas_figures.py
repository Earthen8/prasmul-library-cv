import csv
import shutil
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluasi_model import (  # noqa: E402
    compute_iou,
    load_ground_truth_boxes,
    map_detection_to_eval_class,
)
from src.detector import detect_library_objects, load_yolo_model  # noqa: E402

OUT_ROOT = PROJECT_ROOT / "UAS_deliverables"
FIG_DIR = OUT_ROOT / "gambar"
DEMO_EVAL_DIR = OUT_ROOT / "demo_eval"
GALLERY_DEST_DIR = OUT_ROOT / "lampiran_g_galeri"

DEFAULT_CONF = 0.25
PR_CONF_FLOOR = 0.05
EVAL_IMGSZ = 960
CLASS_NAMES = {0: "person", 1: "belonging"}


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def ensure_output_directories() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    (DEMO_EVAL_DIR / "m0_vs_m2").mkdir(parents=True, exist_ok=True)
    GALLERY_DEST_DIR.mkdir(parents=True, exist_ok=True)


def copy_static_deliverables() -> None:
    src_galleries = PROJECT_ROOT / "results" / "galleries"
    for name in ("m0_failures", "m2_errors", "m0_fail_m2_success"):
        src_dir = src_galleries / name
        dst_dir = GALLERY_DEST_DIR / name
        if src_dir.exists():
            shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)

    summary_csv = src_galleries / "gallery_summary.csv"
    if summary_csv.exists():
        shutil.copy2(summary_csv, GALLERY_DEST_DIR / "gallery_summary.csv")

    f1_src = (
        PROJECT_ROOT
        / "results"
        / "kaggle_output"
        / "prasmul-library-cv"
        / "runs"
        / "detect"
        / "runs"
        / "uas"
        / "iter2_imgsz_seed0"
        / "BoxF1_curve.png"
    )
    if f1_src.exists():
        shutil.copy2(f1_src, FIG_DIR / "ref_BoxF1_curve_M2.png")


def load_rgb_image(path: Path) -> np.ndarray:
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def save_figure(fig: plt.Figure, filename: str) -> Path:
    out_path = FIG_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return out_path


def generate_gambar_1_1() -> None:
    gallery_dir = PROJECT_ROOT / "results" / "galleries" / "m0_failures"
    samples = [
        (
            gallery_dir / "objek_terlewat" / "Rabu_Meja3_008.jpg",
            "(a) Objek Terlewat — Rabu_Meja3_008.jpg (7/8 terlewat)",
        ),
        (
            gallery_dir / "objek_terlewat" / "Rabu_Meja3_016.jpg",
            "(b) Objek Terlewat — Rabu_Meja3_016.jpg (8/8 terlewat)",
        ),
        (
            gallery_dir / "kotak_tidak_pas" / "Rabu_Meja3_009.jpg",
            "(c) Kotak Tidak Pas — Rabu_Meja3_009.jpg (IoU < 0.50)",
        ),
        (
            gallery_dir / "kotak_tidak_pas" / "Rabu_Meja3_011.jpg",
            "(d) Kotak Tidak Pas — Rabu_Meja3_011.jpg (IoU < 0.50)",
        ),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    for ax, (img_path, subtitle) in zip(axes.flat, samples):
        ax.imshow(load_rgb_image(img_path))
        ax.set_title(subtitle, fontsize=10.5, pad=6)
        ax.axis("off")

    fig.suptitle(
        "Contoh Kegagalan Model Pretrained COCO (M0) pada Set Test CCTV Perpustakaan",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        "Keterangan kotak: Hijau = Ground Truth (GT) | Oranye = Kotak Tidak Pas (IoU < 0.50) | Merah = Deteksi Palsu (FP)",
        ha="center",
        fontsize=9.5,
        color="#334155",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    save_figure(fig, "Gambar_1_1_Contoh_Kegagalan_M0.png")


def draw_flowchart_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str,
    edgecolor: str,
) -> None:
    box = patches.FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
    )
    ax.add_patch(box)
    ax.text(x, y + h * 0.20, title, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F172A")
    ax.text(x, y - h * 0.16, body, ha="center", va="center", fontsize=8.8, color="#334155")


def generate_gambar_3_1() -> None:
    steps = [
        ("1. Pengumpulan Data CCTV Primer", "3 kamera (CCTV01, CCTV02, CCTV03) Perpustakaan Universitas Prasetiya Mulya", "#EFF6FF", "#1D4ED8"),
        ("2. Ekstraksi Frame & Anotasi Roboflow", "1.010 gambar (960x576) | 8.350 person + 995 belonging + 107 background (10,6%) | Cross-check 10%", "#EFF6FF", "#1D4ED8"),
        ("3. Split Berbasis Sesi & Audit Kebocoran", "Train (636) / Valid (154) / Test (220: sesi Rabu & Selasa) | periksa_dataset.py (dHash: 0 leak)", "#F0FDFA", "#0D7377"),
        ("4. Evaluasi Baseline M0 (Pretrained COCO)", "yolo11s.pt pada Set Test (220 gambar, conf=0.25) -> mAP@0.5 = 0.1743 (belonging = 0.0000)", "#FEF2F2", "#DC2626"),
        ("5. Fine-Tuning M1 & 3 Iterasi Menuju M2 (Kaggle GPU T4 x2)", "M1 (640), Iter1 (hsv_v=0.5), Iter2 (imgsz=960), Iter3 (yolo11m+960) | Seed 0 & 42 | Seleksi via Val", "#F0FDF4", "#15803D"),
        ("6. Evaluasi Final Set Test & Analisis Kesalahan", "1x uji akhir Set Test (M2 mAP@0.5 = 0.5968) + klasifikasi 24 sampel error M2 & variasi antar-seed", "#F0FDF4", "#15803D"),
        ("7. Implementasi Dashboard Streamlit & Demo Baru", "app.py pada 15 klip demo/cut-demo/ | Okupansi kursi ROI, barang tertinggal & heatmap trafik", "#F8FAFC", "#1B365D"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 11.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.grid(False)

    ys = np.linspace(0.89, 0.10, len(steps))
    box_w, box_h = 0.86, 0.088
    for idx, ((title, body, fc, ec), y) in enumerate(zip(steps, ys)):
        draw_flowchart_box(ax, 0.5, float(y), box_w, box_h, title, body, fc, ec)
        if idx < len(steps) - 1:
            ax.annotate(
                "",
                xy=(0.5, float(ys[idx + 1]) + box_h / 2 + 0.008),
                xytext=(0.5, float(y) - box_h / 2 - 0.008),
                arrowprops={"arrowstyle": "-|>", "lw": 2.0, "color": "#475569"},
            )

    ax.set_title("Alur Penelitian Sistem Smart Library Monitoring Berbasis YOLO11", fontsize=13, pad=10)
    save_figure(fig, "Gambar_3_1_Alur_Penelitian.png")


def annotate_bars(ax: plt.Axes, bars: object, fmt: str = "{:.4f}", fontsize: float = 7.6) -> None:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
        )


def generate_gambar_4_1() -> None:
    df = pd.read_csv(PROJECT_ROOT / "results" / "perbandingan_m0_m1_m2.csv")
    models = ["M0\n(Pretrained)", "M1\n(Baseline FT)", "M2\n(Final 960)"]
    colors = ["#94A3B8", "#3B82F6", "#0D9488"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4))
    x1 = np.arange(3)
    width = 0.27
    class_cols = [("mAP50", "Semua Kelas"), ("person_mAP50", "person"), ("belonging_mAP50", "belonging")]
    for idx, row in df.iterrows():
        vals = [float(row[col]) for col, _ in class_cols]
        bars = ax1.bar(x1 + (idx - 1) * width, vals, width, label=models[idx].replace("\n", " "), color=colors[idx])
        annotate_bars(ax1, bars)

    ax1.set_xticks(x1)
    ax1.set_xticklabels([label for _, label in class_cols])
    ax1.set_ylim(0, 0.82)
    ax1.set_ylabel("mAP@0.5")
    ax1.set_title("(a) Perbandingan mAP@0.5 Keseluruhan & Per Kelas")
    ax1.legend(loc="upper right", fontsize=8.5)

    metric_cols = [("precision", "Precision"), ("recall", "Recall"), ("mAP50", "mAP@0.5"), ("mAP50_95", "mAP@0.5:0.95")]
    x2 = np.arange(len(metric_cols)) * 1.15
    width2 = 0.30
    for idx, row in df.iterrows():
        vals = [float(row[col]) for col, _ in metric_cols]
        bars = ax2.bar(x2 + (idx - 1) * width2, vals, width2, label=models[idx].replace("\n", " "), color=colors[idx])
        annotate_bars(ax2, bars, fontsize=7.4)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([label for _, label in metric_cols])
    ax2.set_ylim(0, 0.90)
    ax2.set_ylabel("Skor Metrik")
    ax2.set_title("(b) Keempat Metrik Standar Set Test (Semua Kelas)")
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Evaluasi Kuantitatif M0, M1, dan M2 pada Set Test (220 Gambar, imgsz=960, conf=0.25)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_figure(fig, "Gambar_4_1_Perbandingan_mAP_M0_M1_M2.png")


def load_training_csv(run_name: str) -> pd.DataFrame:
    csv_path = (
        PROJECT_ROOT
        / "results"
        / "kaggle_output"
        / "prasmul-library-cv"
        / "runs"
        / "detect"
        / "runs"
        / "uas"
        / run_name
        / "results.csv"
    )
    df = pd.read_csv(csv_path)
    df.columns = [col.strip() for col in df.columns]
    return df


def generate_gambar_4_2() -> None:
    m1 = load_training_csv("m1_seed0")
    m2 = load_training_csv("iter2_imgsz_seed0")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))

    axes[0, 0].plot(m1["epoch"], m1["train/box_loss"], color="#60A5FA", label="M1 Train Box Loss")
    axes[0, 0].plot(m1["epoch"], m1["val/box_loss"], color="#2563EB", linestyle="--", label="M1 Val Box Loss")
    axes[0, 0].plot(m2["epoch"], m2["train/box_loss"], color="#2DD4BF", label="M2 Train Box Loss")
    axes[0, 0].plot(m2["epoch"], m2["val/box_loss"], color="#0F766E", linestyle="--", label="M2 Val Box Loss")
    axes[0, 0].set_title("(a) Box Loss (Train vs Validation)")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(m1["epoch"], m1["train/cls_loss"], color="#60A5FA", label="M1 Train Cls Loss")
    axes[0, 1].plot(m1["epoch"], m1["val/cls_loss"], color="#2563EB", linestyle="--", label="M1 Val Cls Loss")
    axes[0, 1].plot(m2["epoch"], m2["train/cls_loss"], color="#2DD4BF", label="M2 Train Cls Loss")
    axes[0, 1].plot(m2["epoch"], m2["val/cls_loss"], color="#0F766E", linestyle="--", label="M2 Val Cls Loss")
    axes[0, 1].set_title("(b) Classification Loss (Train vs Validation)")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].plot(m1["epoch"], m1["metrics/mAP50(B)"], color="#2563EB", linewidth=1.8, label=f"M1 (maks: {m1['metrics/mAP50(B)'].max():.4f})")
    axes[1, 0].plot(m2["epoch"], m2["metrics/mAP50(B)"], color="#0D9488", linewidth=1.8, label=f"M2 (maks: {m2['metrics/mAP50(B)'].max():.4f})")
    axes[1, 0].set_title("(c) Kurva mAP@0.5 (Set Validasi)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("mAP@0.5")
    axes[1, 0].legend(loc="lower right", fontsize=8.5)

    axes[1, 1].plot(m1["epoch"], m1["metrics/mAP50-95(B)"], color="#2563EB", linewidth=1.8, label=f"M1 (maks: {m1['metrics/mAP50-95(B)'].max():.4f})")
    axes[1, 1].plot(m2["epoch"], m2["metrics/mAP50-95(B)"], color="#0D9488", linewidth=1.8, label=f"M2 (maks: {m2['metrics/mAP50-95(B)'].max():.4f})")
    axes[1, 1].set_title("(d) Kurva mAP@0.5:0.95 (Set Validasi)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("mAP@0.5:0.95")
    axes[1, 1].legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Kurva Pelatihan M1 (640px) vs M2 (960px) Selama 100 Epoch di Kaggle GPU T4 x2", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, "Gambar_4_2_Kurva_Pelatihan_M1_dan_M2.png")


def collect_test_predictions(
    model_weights: str,
    image_files: list[Path],
    labels_dir: Path,
) -> tuple[dict[str, list[tuple[int, float, tuple[int, int, int, int]]]], dict[str, list[tuple[int, tuple[int, int, int, int]]]]]:
    model = load_yolo_model(model_weights)
    preds_by_image: dict[str, list[tuple[int, float, tuple[int, int, int, int]]]] = {}
    gt_by_image: dict[str, list[tuple[int, tuple[int, int, int, int]]]] = {}

    for img_path in image_files:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        gt_by_image[img_path.name] = load_ground_truth_boxes(labels_dir / f"{img_path.stem}.txt", w, h)
        dets = detect_library_objects(model, frame, confidence_threshold=PR_CONF_FLOOR, inference_size=EVAL_IMGSZ)
        preds_by_image[img_path.name] = [
            (map_detection_to_eval_class(obj), float(obj.confidence), obj.bbox) for obj in dets
        ]
    return preds_by_image, gt_by_image


def compute_confusion_matrix_3x3(
    preds_by_image: dict[str, list[tuple[int, float, tuple[int, int, int, int]]]],
    gt_by_image: dict[str, list[tuple[int, tuple[int, int, int, int]]]],
    conf_thr: float = DEFAULT_CONF,
    iou_thr: float = 0.50,
) -> np.ndarray:
    matrix = np.zeros((3, 3), dtype=int)
    for img_name, gt_boxes in gt_by_image.items():
        preds = [p for p in preds_by_image.get(img_name, []) if p[1] >= conf_thr]
        preds.sort(key=lambda item: item[1], reverse=True)
        matched_gt: set[int] = set()
        for pred_cls, _conf, pred_box in preds:
            best_iou, best_gt_idx = 0.0, -1
            for gt_idx, (_gt_cls, gt_box) in enumerate(gt_boxes):
                if gt_idx in matched_gt:
                    continue
                iou = compute_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou, best_gt_idx = iou, gt_idx
            if best_gt_idx >= 0 and best_iou >= iou_thr:
                gt_cls = gt_boxes[best_gt_idx][0]
                matched_gt.add(best_gt_idx)
                matrix[pred_cls, gt_cls] += 1
            else:
                matrix[pred_cls, 2] += 1
        for gt_idx, (gt_cls, _gt_box) in enumerate(gt_boxes):
            if gt_idx not in matched_gt:
                matrix[2, gt_cls] += 1
    return matrix


def compute_pr_curve_points(
    preds_by_image: dict[str, list[tuple[int, float, tuple[int, int, int, int]]]],
    gt_by_image: dict[str, list[tuple[int, tuple[int, int, int, int]]]],
    target_cls: int,
    iou_thr: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, float]:
    cls_preds = [
        (img_name, conf, box)
        for img_name, items in preds_by_image.items()
        for cls_id, conf, box in items
        if cls_id == target_cls
    ]
    cls_gt = {
        img_name: [box for cls_id, box in boxes if cls_id == target_cls]
        for img_name, boxes in gt_by_image.items()
    }
    total_gt = sum(len(boxes) for boxes in cls_gt.values())
    if total_gt == 0 or not cls_preds:
        return np.array([0.0, 1.0]), np.array([0.0, 0.0]), 0.0

    cls_preds.sort(key=lambda item: item[1], reverse=True)
    matched: dict[str, set[int]] = {img: set() for img in cls_gt}
    tp = np.zeros(len(cls_preds), dtype=np.float64)
    fp = np.zeros(len(cls_preds), dtype=np.float64)

    for idx, (img_name, _conf, pred_box) in enumerate(cls_preds):
        best_iou, best_idx = 0.0, -1
        for gt_idx, gt_box in enumerate(cls_gt.get(img_name, [])):
            if gt_idx in matched[img_name]:
                continue
            iou = compute_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou, best_idx = iou, gt_idx
        if best_idx >= 0 and best_iou >= iou_thr:
            tp[idx] = 1.0
            matched[img_name].add(best_idx)
        else:
            fp[idx] = 1.0

    recalls = np.cumsum(tp) / float(total_gt)
    precisions = np.cumsum(tp) / np.maximum(np.cumsum(tp) + np.cumsum(fp), 1e-9)
    mrec = np.concatenate(([0.0], recalls, [recalls[-1]]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))
    return recalls, precisions, ap


def plot_confusion_heatmap(ax: plt.Axes, matrix: np.ndarray, title: str) -> None:
    col_sums = np.maximum(matrix.sum(axis=0, keepdims=True), 1)
    norm = matrix / col_sums
    ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    labels = ["person", "belonging", "background"]
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Kelas Ground Truth")
    ax.set_ylabel("Kelas Prediksi")
    ax.set_title(title)
    ax.grid(False)

    for r in range(3):
        for c in range(3):
            val = matrix[r, c]
            pct = norm[r, c] * 100.0
            text_color = "white" if norm[r, c] > 0.55 else "#0F172A"
            ax.text(c, r, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=text_color, fontsize=9, fontweight="bold")


def generate_gambar_4_3(
    m0_preds: dict[str, list[tuple[int, float, tuple[int, int, int, int]]]],
    m2_preds: dict[str, list[tuple[int, float, tuple[int, int, int, int]]]],
    gt_by_image: dict[str, list[tuple[int, tuple[int, int, int, int]]]],
) -> None:
    cm_m0 = compute_confusion_matrix_3x3(m0_preds, gt_by_image, conf_thr=DEFAULT_CONF)
    cm_m2 = compute_confusion_matrix_3x3(m2_preds, gt_by_image, conf_thr=DEFAULT_CONF)
    print("CONFUSION_MATRIX_M0:\n", cm_m0)
    print("CONFUSION_MATRIX_M2:\n", cm_m2)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    plot_confusion_heatmap(axes[0, 0], cm_m0, "(a) Confusion Matrix M0 — Set Test (conf=0.25)")
    plot_confusion_heatmap(axes[0, 1], cm_m2, "(b) Confusion Matrix M2 — Set Test (conf=0.25)")

    r0_p, p0_p, ap0_p = compute_pr_curve_points(m0_preds, gt_by_image, target_cls=0)
    r2_p, p2_p, ap2_p = compute_pr_curve_points(m2_preds, gt_by_image, target_cls=0)
    axes[1, 0].plot(r0_p, p0_p, color="#94A3B8", linewidth=2.0, label=f"M0 (PR conf>=0.05: {ap0_p:.4f} | @0.25: 0.3487)")
    axes[1, 0].plot(r2_p, p2_p, color="#0D9488", linewidth=2.2, label=f"M2 (PR conf>=0.05: {ap2_p:.4f} | @0.25: 0.6722)")
    axes[1, 0].set_xlim(0, 1)
    axes[1, 0].set_ylim(0, 1.02)
    axes[1, 0].set_xlabel("Recall")
    axes[1, 0].set_ylabel("Precision")
    axes[1, 0].set_title("(c) Kurva Precision-Recall — Kelas person")
    axes[1, 0].legend(loc="lower left", fontsize=8.0)

    r0_b, p0_b, ap0_b = compute_pr_curve_points(m0_preds, gt_by_image, target_cls=1)
    r2_b, p2_b, ap2_b = compute_pr_curve_points(m2_preds, gt_by_image, target_cls=1)
    axes[1, 1].plot(r0_b, p0_b, color="#94A3B8", linewidth=2.0, label=f"M0 (PR conf>=0.05: {ap0_b:.4f} | @0.25: 0.0000)")
    axes[1, 1].plot(r2_b, p2_b, color="#EA580C", linewidth=2.2, label=f"M2 (PR conf>=0.05: {ap2_b:.4f} | @0.25: 0.5214)")
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(0, 1.02)
    axes[1, 1].set_xlabel("Recall")
    axes[1, 1].set_ylabel("Precision")
    axes[1, 1].set_title("(d) Kurva Precision-Recall — Kelas belonging")
    axes[1, 1].legend(loc="upper right", fontsize=8.0)

    fig.suptitle("Confusion Matrix dan Kurva Precision-Recall M0 vs M2 pada Set Test (220 Gambar)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, "Gambar_4_3_Confusion_Matrix_dan_Kurva_PR_M0_vs_M2.png")


def draw_detections_on_frame(
    frame_bgr: np.ndarray,
    dets: list,
    banner: str,
) -> np.ndarray:
    canvas = frame_bgr.copy()
    for obj in dets:
        x1, y1, x2, y2 = obj.bbox
        color = (34, 197, 94) if obj.is_person else (249, 115, 22)
        bgr = (color[2], color[1], color[0])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, 2)
        tag = f"{'P' if obj.is_person else 'B'} {obj.confidence:.2f}"
        cv2.putText(canvas, tag, (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (15, 23, 42), -1)
    cv2.putText(canvas, banner, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def pick_test_comparison_images(gt_by_image: dict[str, list[tuple[int, tuple[int, int, int, int]]]]) -> list[str]:
    picked: list[str] = []
    if "Rabu_Meja3_008.jpg" in gt_by_image:
        picked.append("Rabu_Meja3_008.jpg")
    for prefix in ("Rabu_Rak1", "Selasa_Rak"):
        for name, boxes in sorted(gt_by_image.items()):
            has_both = any(c == 0 for c, _ in boxes) and any(c == 1 for c, _ in boxes)
            if name.startswith(prefix) and has_both and name not in picked:
                picked.append(name)
                break
    for name in sorted(gt_by_image):
        if len(picked) >= 3:
            break
        if name not in picked:
            picked.append(name)
    return picked[:3]


def generate_gambar_4_4(
    images_dir: Path,
    gt_by_image: dict[str, list[tuple[int, tuple[int, int, int, int]]]],
) -> None:
    chosen = pick_test_comparison_images(gt_by_image)
    specs = [
        ("M0 Pretrained", "yolo11s.pt"),
        ("M1 Baseline FT (640)", str(PROJECT_ROOT / "weights" / "m1_best.pt")),
        ("M2 Final (960)", str(PROJECT_ROOT / "best.pt")),
    ]
    loaded = [(label, load_yolo_model(path)) for label, path in specs]

    fig, axes = plt.subplots(len(chosen), 3, figsize=(15.5, 10.8))
    for r_idx, img_name in enumerate(chosen):
        frame = cv2.imread(str(images_dir / img_name))
        gt_boxes = gt_by_image[img_name]
        gt_p = sum(1 for c, _ in gt_boxes if c == 0)
        gt_b = sum(1 for c, _ in gt_boxes if c == 1)
        for c_idx, (model_label, model) in enumerate(loaded):
            dets = detect_library_objects(model, frame, confidence_threshold=DEFAULT_CONF, inference_size=EVAL_IMGSZ)
            det_p = sum(1 for d in dets if d.is_person)
            det_b = sum(1 for d in dets if d.is_belonging)
            banner = f"{model_label} | {det_p}P,{det_b}B (GT: {gt_p}P,{gt_b}B)"
            axes[r_idx, c_idx].imshow(draw_detections_on_frame(frame, dets, banner))
            axes[r_idx, c_idx].axis("off")
            if c_idx == 1:
                axes[r_idx, c_idx].set_title(f"Sampel Set Test: {img_name}", fontsize=10.2, pad=8)

    fig.suptitle("Perbandingan Visual Hasil Deteksi M0, M1, dan M2 pada Set Test (Hijau: person | Oranye: belonging)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.0)
    save_figure(fig, "Gambar_4_4_Perbandingan_Visual_M0_M1_M2.png")


def generate_gambar_4_4b() -> None:
    m2_dir = PROJECT_ROOT / "results" / "galleries" / "m2_errors"
    fig = plt.figure(figsize=(14, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.45])

    ax_bar = fig.add_subplot(gs[0, :])
    cats = ["Objek Terlewat (False Negative)", "Kotak Tidak Pas (IoU < 0.50)", "Deteksi Palsu (False Positive)"]
    counts = [13, 7, 4]
    bars = ax_bar.barh(cats[::-1], counts[::-1], color=["#EAB308", "#F97316", "#DC2626"], height=0.55)
    for bar in bars:
        w = bar.get_width()
        ax_bar.text(w + 0.3, bar.get_y() + bar.get_height() / 2, f"{int(w)} ({w / 24 * 100:.1f}%)", va="center", fontweight="bold")
    ax_bar.set_xlim(0, 16)
    ax_bar.set_xlabel("Jumlah Sampel pada Galeri Error M2 (Total = 24 Sampel)")
    ax_bar.set_title("(a) Distribusi Kategori Kesalahan Model Terbaik M2")

    examples = [
        (m2_dir / "objek_terlewat" / "Rabu_Meja3_016.jpg", "(b) Objek Terlewat — Rabu_Meja3_016.jpg"),
        (m2_dir / "kotak_tidak_pas" / "Rabu_Meja3_012.jpg", "(c) Kotak Tidak Pas — Rabu_Meja3_012.jpg"),
        (m2_dir / "deteksi_palsu" / "Rabu_Meja3_009.jpg", "(d) Deteksi Palsu — Rabu_Meja3_009.jpg"),
    ]
    for col_idx, (img_path, subtitle) in enumerate(examples):
        ax_img = fig.add_subplot(gs[1, col_idx])
        ax_img.imshow(load_rgb_image(img_path))
        ax_img.set_title(subtitle, fontsize=9.8)
        ax_img.axis("off")

    fig.suptitle("Analisis Kesalahan Model Terbaik M2 pada Set Test", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, "Gambar_4_4b_Analisis_Kesalahan_M2.png")


def evaluate_cut_demo_30_frames() -> tuple[pd.DataFrame, dict[str, dict]]:
    m0_model = load_yolo_model("yolo11s.pt")
    m2_model = load_yolo_model(str(PROJECT_ROOT / "best.pt"))
    clips = sorted((PROJECT_ROOT / "demo" / "cut-demo").glob("*/*.mp4"))
    if len(clips) != 15:
        raise RuntimeError(f"Expected 15 demo clips in demo/cut-demo/, found {len(clips)}")

    rows: list[dict] = []
    best_per_cam: dict[str, dict] = {}
    for clip_path in clips:
        camera = clip_path.parent.name
        cap = cv2.VideoCapture(str(clip_path))
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        for frac_tag, f_idx in (("25pct", int(total_frames * 0.25)), ("75pct", min(total_frames - 1, int(total_frames * 0.75)))):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            t0 = time.perf_counter()
            m0_dets = detect_library_objects(m0_model, frame, confidence_threshold=DEFAULT_CONF, inference_size=EVAL_IMGSZ)
            m0_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            m2_dets = detect_library_objects(m2_model, frame, confidence_threshold=DEFAULT_CONF, inference_size=EVAL_IMGSZ)
            m2_ms = (time.perf_counter() - t1) * 1000.0

            m0_p = sum(1 for d in m0_dets if d.is_person)
            m0_b = sum(1 for d in m0_dets if d.is_belonging)
            m2_p = sum(1 for d in m2_dets if d.is_person)
            m2_b = sum(1 for d in m2_dets if d.is_belonging)

            frame_id = f"{clip_path.stem}_{frac_tag}"
            img_m0 = draw_detections_on_frame(frame, m0_dets, f"M0 | {camera} {clip_path.stem} | {m0_p}P,{m0_b}B | {m0_ms:.1f}ms")
            img_m2 = draw_detections_on_frame(frame, m2_dets, f"M2 | {camera} {clip_path.stem} | {m2_p}P,{m2_b}B | {m2_ms:.1f}ms")
            side_rgb = np.hstack([img_m0, img_m2])
            cv2.imwrite(str(DEMO_EVAL_DIR / "m0_vs_m2" / f"{frame_id}.jpg"), cv2.cvtColor(side_rgb, cv2.COLOR_RGB2BGR))

            score = (m2_p - m0_p) + m2_b * 2
            if camera not in best_per_cam or score > best_per_cam[camera]["score"]:
                best_per_cam[camera] = {"score": score, "left": img_m0, "right": img_m2, "frame_id": frame_id}

            rows.append(
                {
                    "frame_id": frame_id,
                    "camera": camera,
                    "clip": clip_path.name,
                    "frame_idx": f_idx,
                    "m0_person": m0_p,
                    "m0_belonging": m0_b,
                    "m2_person": m2_p,
                    "m2_belonging": m2_b,
                    "m0_ms": round(m0_ms, 2),
                    "m2_ms": round(m2_ms, 2),
                    "manual_person_isi_sendiri": "",
                }
            )
        cap.release()

    df_demo = pd.DataFrame(rows)
    df_demo.to_csv(DEMO_EVAL_DIR / "demo_30frames_m0_vs_m2.csv", index=False)
    return df_demo, best_per_cam


def generate_gambar_4_5(best_per_cam: dict[str, dict]) -> None:
    cams = ["CCTV01", "CCTV02", "CCTV03"]
    fig, axes = plt.subplots(3, 2, figsize=(14, 11.5))
    for r_idx, cam in enumerate(cams):
        item = best_per_cam[cam]
        axes[r_idx, 0].imshow(item["left"])
        axes[r_idx, 0].set_title(f"{cam} — M0 Pretrained ({item['frame_id']})", fontsize=10)
        axes[r_idx, 0].axis("off")

        axes[r_idx, 1].imshow(item["right"])
        axes[r_idx, 1].set_title(f"{cam} — M2 Final ({item['frame_id']})", fontsize=10)
        axes[r_idx, 1].axis("off")

    fig.suptitle("Hasil Demo Perbandingan M0 vs M2 pada Rekaman CCTV Baru (demo/cut-demo/)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, "Gambar_4_5_Hasil_Demo_CCTV_M0_vs_M2.png")


def generate_gambar_4_6() -> None:
    exp_df = pd.read_csv(PROJECT_ROOT / "results" / "kaggle_output" / "prasmul-library-cv" / "results" / "tabel_percobaan_uas.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    configs = [
        ("M1\nyolo11s 640", 18.28, 17.5, 0.8451, "#3B82F6"),
        ("M2\nyolo11s 960", 18.31, 35.7, 0.8402, "#0D9488"),
        ("Iter3\nyolo11m 960", 38.80, 78.8, 0.8413, "#F97316"),
    ]
    labels = [c[0] for c in configs]
    sizes = [c[1] for c in configs]
    times = [c[2] for c in configs]
    x = np.arange(len(configs))
    b1 = ax1.bar(x - 0.18, times, 0.35, color="#0D9488", label="Waktu Latih Kaggle T4 x2 (menit)")
    b2 = ax1.bar(x + 0.18, sizes, 0.35, color="#64748B", label="Ukuran Bobot best.pt (MB)")
    annotate_bars(ax1, b1, fmt="{:.1f}")
    annotate_bars(ax1, b2, fmt="{:.1f}")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 92)
    ax1.set_ylabel("Waktu Latih (menit) / Ukuran File (MB)")
    ax1.set_title("(a) Perbandingan Biaya Pelatihan & Ukuran Bobot Model")
    ax1.legend(loc="upper left", fontsize=8.5)

    stages = ["m1", "iter1_aug", "iter2_imgsz", "iter3_m2"]
    stage_labels = ["M1 (640)", "Iter1 Aug", "M2 (960)", "Iter3 (11m)"]
    s0 = [float(exp_df[exp_df["experiment"] == f"{st}_seed0"]["val_mAP50"].iloc[0]) for st in stages]
    s42 = [float(exp_df[exp_df["experiment"] == f"{st}_seed42"]["val_mAP50"].iloc[0]) for st in stages]
    x2 = np.arange(len(stages))
    b_s0 = ax2.bar(x2 - 0.17, s0, 0.34, color="#2563EB", label="Seed = 0")
    b_s42 = ax2.bar(x2 + 0.17, s42, 0.34, color="#14B8A6", label="Seed = 42")
    annotate_bars(ax2, b_s0, fmt="{:.4f}")
    annotate_bars(ax2, b_s42, fmt="{:.4f}")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(stage_labels)
    ax2.set_ylim(0.75, 0.875)
    ax2.set_ylabel("Validation mAP@0.5")
    ax2.set_title("(b) Konsistensi Antar-Seed (Selisih Maks = 0.0042)")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Analisis Biaya Komputasi, Ukuran Model, dan Stabilitas Variasi Antar-Seed", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_figure(fig, "Gambar_4_6_Biaya_vs_Akurasi_dan_F1.png")


def main() -> None:
    configure_plot_style()
    ensure_output_directories()
    copy_static_deliverables()

    generate_gambar_1_1()
    generate_gambar_3_1()
    generate_gambar_4_1()
    generate_gambar_4_2()
    generate_gambar_4_4b()
    generate_gambar_4_6()

    test_images_dir = PROJECT_ROOT / "dataset" / "test" / "images"
    test_labels_dir = PROJECT_ROOT / "dataset" / "test" / "labels"
    test_images = sorted(p for p in test_images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"Running M0 & M2 collection on {len(test_images)} test images...")
    m0_preds, gt_by_image = collect_test_predictions("yolo11s.pt", test_images, test_labels_dir)
    m2_preds, _ = collect_test_predictions(str(PROJECT_ROOT / "best.pt"), test_images, test_labels_dir)

    generate_gambar_4_3(m0_preds, m2_preds, gt_by_image)
    generate_gambar_4_4(test_images_dir, gt_by_image)

    print("Running 30-frame unseen demo evaluation on demo/cut-demo/...")
    df_demo, best_per_cam = evaluate_cut_demo_30_frames()
    generate_gambar_4_5(best_per_cam)

    print("\n=== DEMO 30-FRAME SUMMARY BY CAMERA ===")
    summary = df_demo.groupby("camera").agg(
        frames=("frame_id", "count"),
        m0_person=("m0_person", "sum"),
        m0_belonging=("m0_belonging", "sum"),
        m2_person=("m2_person", "sum"),
        m2_belonging=("m2_belonging", "sum"),
        m0_ms_avg=("m0_ms", "mean"),
        m2_ms_avg=("m2_ms", "mean"),
    )
    print(summary.round(2))
    print("OVERALL:", df_demo[["m0_person", "m0_belonging", "m2_person", "m2_belonging"]].sum().to_dict())
    print(
        "OVERALL LATENCY (ms):",
        round(float(df_demo["m0_ms"].mean()), 2),
        "->",
        round(float(df_demo["m2_ms"].mean()), 2),
        f"({1000.0 / float(df_demo['m2_ms'].mean()):.2f} FPS)",
    )


if __name__ == "__main__":
    main()
