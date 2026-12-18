"""Evaluasi confusion matrix, ringkasan fold, dan ekspor CSV."""

from pathlib import Path

import matplotlib.pyplot as plt
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

from dataset_segmentasi import CLASS_NAMES


def compute_metrics_from_cm(cm):

    cm = np.asarray(cm, dtype=np.int64)
    tp = np.diag(cm).astype(float)

    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    union = support + predicted - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    total = int(cm.sum())

    return {
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "miou": float(iou.mean()),
        "total_pixels": total,
        "precision_per_class": precision,
        "recall_per_class": recall,
        "f1_per_class": f1,
        "iou_per_class": iou,
    }


def evaluate_model(model, loader, num_classes, fold, dataset_name, save_dir=None):

    total_loss, batches = 0.0, 0
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    
    for images, labels in tqdm(loader(), desc=f"{dataset_name} Fold {fold}"):

        flat_images = mx.reshape(images, (-1, images.shape[-1]))
        flat_labels = mx.reshape(labels, (-1,))

        model.forward(flat_images)
        loss = mx.mean(nn.losses.cross_entropy(mx.array(model.cache["v"]), flat_labels))
        predicted = mx.argmax(mx.array(model.cache["y_out"]), axis=1)
        mx.eval(loss, predicted)
        total_loss += loss.item()
        batches += 1
        cm += confusion_matrix(np.array(flat_labels), np.array(predicted),
                               labels=range(num_classes))
    metrics = compute_metrics_from_cm(cm)
    metrics.update({"loss": total_loss / max(batches, 1), "confusion_matrix": cm})
    
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(9, 7))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.title(f"Confusion Matrix - {dataset_name} Fold {fold}")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        plt.savefig(save_dir / f"confusion_matrix_{dataset_name.lower()}_custom_fold{fold}.png",
                    dpi=300, bbox_inches="tight")
        plt.close()
    return metrics


def append_result(rows, per_class_rows, scenario, dataset_name, fold, result):
    rows.append({
        "Skenario": scenario, "Dataset": dataset_name, "Fold": fold,
        "Loss": result["loss"], "Accuracy": result["accuracy"],
        "Precision_Macro": result["precision_macro"],
        "Recall_Macro": result["recall_macro"], "F1_Macro": result["f1_macro"],
        "mIoU": result["miou"], "Total_Pixels": result["total_pixels"],
    })
    support = result["confusion_matrix"].sum(axis=1)
    for index, class_name in enumerate(CLASS_NAMES):
        per_class_rows.append({
            "Skenario": scenario, "Dataset": dataset_name, "Fold": fold, "Class": class_name,
            "Precision": result["precision_per_class"][index],
            "Recall": result["recall_per_class"][index],
            "F1": result["f1_per_class"][index], "IoU": result["iou_per_class"][index],
            "Support_Pixels": int(support[index]),
        })


def build_summary(rows):
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    metrics = ["Loss", "Accuracy", "Precision_Macro", "Recall_Macro", "F1_Macro", "mIoU"]
    summaries = []
    for dataset_name, group in frame.groupby("Dataset", sort=False):
        for label, operation in (("Mean", "mean"), ("Std", "std")):
            row = {"Skenario": group.iloc[0]["Skenario"], "Dataset": dataset_name,
                   "Fold": label, "Total_Pixels": None}
            for metric in metrics:
                row[metric] = getattr(group[metric], operation)(ddof=0) if operation == "std" else group[metric].mean()
            summaries.append(row)
    return pd.concat([frame, pd.DataFrame(summaries)], ignore_index=True)


def export_results(rows, per_class_rows, save_dir, scenario):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    summary = build_summary(rows)
    per_class = pd.DataFrame(per_class_rows)
    numeric_path = save_dir / f"evaluasi_lengkap_{scenario}.csv"
    percent_path = save_dir / f"evaluasi_lengkap_{scenario}_persen.csv"
    class_path = save_dir / f"evaluasi_per_kelas_{scenario}.csv"
    summary.to_csv(numeric_path, index=False)
    per_class.to_csv(class_path, index=False)
    percent = summary.copy()
    for column in ["Accuracy", "Precision_Macro", "Recall_Macro", "F1_Macro", "mIoU"]:
        percent[column] = percent[column].map(lambda value: f"{value * 100:.2f}%")
    percent.to_csv(percent_path, index=False)
    return summary, percent, per_class
