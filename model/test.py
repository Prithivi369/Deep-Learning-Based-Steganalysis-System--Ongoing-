import csv
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import torchvision
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import f1_score, confusion_matrix, classification_report

from dataset import accuracy_metric

def test_one_epoch(model, test_loader, device : str, class_labels):
    #counters for both correct and total predictions
    correct = 0
    total = 0
    all_f1_scores = []
    all_true = []   # accumulated ground-truth labels across all batches
    all_pred = []   # accumulated predicted labels across all batches

    with torch.no_grad():  # does not calculate gradients for performance optimization (does not store gradient graphs)
        model.eval()  # puts into an evaluation state (drops droput layer and changes normalization layer)

        with tqdm(range(len(test_loader))) as pbar:
            for batch_inputs, batch_labels in test_loader:
                batch_inputs, batch_labels = (
                    batch_inputs.to(device),
                    batch_labels.to(device),
                )
                batch_outputs = F.sigmoid(model(batch_inputs)).view(batch_labels.size(0), -1)

                predicted_classes = torch.argmax(batch_outputs, axis=1)
                new_correct, new_total = accuracy_metric(predicted_classes, batch_labels)
                correct += new_correct
                total += new_total
                f1_scores = f1_score(batch_labels.cpu(), predicted_classes.cpu(), average=None,
                                     labels=list(range(len(class_labels))), zero_division=0)

                all_f1_scores.append(f1_scores)
                all_true.extend(batch_labels.cpu().tolist())
                all_pred.extend(predicted_classes.cpu().tolist())

                status = {"acc": f"{round(100 * correct / total, 3):.2f}%"}
                for class_label, f1 in zip(class_labels, f1_scores):
                    status[class_label] = f1
                pbar.set_postfix(status)
                pbar.update()

    # calculate and print out accuracy
    accuracy = round(100 * correct / total, 3)
    print(f"Accuracy at end of epoch: {accuracy}%")

    average_f1 = sum(all_f1_scores) / len(all_f1_scores)

    # Return signature is backward-compatible: (accuracy, per_class_f1, y_true, y_pred)
    # Existing callers that only unpack 2 values still work because they use positional indexing.
    return accuracy, average_f1, all_true, all_pred


def save_results(experiment_id: str, y_true: list, y_pred: list,
                 class_labels: list, results_dir: str = "../results") -> None:
    """
    Save confusion matrix PNG and classification report CSV to results/{experiment_id}/.
    Called once per experiment (after training completes) by run_experiments.py.
    """
    out = os.path.join(results_dir, experiment_id)
    os.makedirs(out, exist_ok=True)

    # ── Confusion matrix PNG ──────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_labels))))
    fig, ax = plt.subplots(figsize=(max(6, len(class_labels)), max(5, len(class_labels))))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(class_labels)),
        yticks=range(len(class_labels)),
        xticklabels=class_labels,
        yticklabels=class_labels,
        xlabel="Predicted",
        ylabel="True",
        title=f"Confusion Matrix — {experiment_id}",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    png_path = os.path.join(out, "confusion_matrix.png")
    plt.savefig(png_path, dpi=150)
    plt.close()
    print(f"  [results] confusion matrix → {png_path}")

    # ── Classification report CSV ─────────────────────────────────────────────
    report = classification_report(
        y_true, y_pred,
        labels=list(range(len(class_labels))),
        target_names=class_labels,
        output_dict=True,
        zero_division=0,
    )
    csv_path = os.path.join(out, "metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "precision", "recall", "f1-score", "support"])
        for label in class_labels:
            r = report.get(label, {})
            writer.writerow([
                label,
                round(r.get("precision", 0), 4),
                round(r.get("recall", 0), 4),
                round(r.get("f1-score", 0), 4),
                int(r.get("support", 0)),
            ])
        # macro / weighted averages
        for avg_key in ("macro avg", "weighted avg"):
            r = report.get(avg_key, {})
            writer.writerow([
                avg_key,
                round(r.get("precision", 0), 4),
                round(r.get("recall", 0), 4),
                round(r.get("f1-score", 0), 4),
                int(r.get("support", 0)),
            ])
        writer.writerow(["accuracy", "", "", round(report.get("accuracy", 0), 4), ""])
    print(f"  [results] metrics CSV      → {csv_path}")