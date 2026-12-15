from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parent

OUTPUT = ROOT / "final_evaluation"
OUTPUT.mkdir(exist_ok=True)


# ==========================================
# LOAD SAVED METRICS
# ==========================================

def load_metrics(archive, filename="metrics.json"):

    with zipfile.ZipFile(ROOT / archive) as z:
        return json.loads(z.read(filename))


m1 = load_metrics("topic9_model1_word_char.zip")
m2 = load_metrics("topic9_model2_hybrid.zip")
m3 = load_metrics("topic9_model3_multipooling.zip")

m4 = load_metrics(
    "experiment3_reports.zip",
    "test_metrics.json"
)["ensemble"]


# ==========================================
# MODEL COMPARISON
# ==========================================

results = pd.DataFrame({
    "Model": [
        "SVM",
        "CNN + BiLSTM",
        "MARBERT",
        "Ensemble"
    ],

    "Accuracy": [
        m1["test_accuracy"],
        m2["test_accuracy"],
        m3["test_accuracy"],
        m4["accuracy"]
    ],

    "Macro-F1": [
        m1["test_macro_f1"],
        m2["test_macro_f1"],
        m3["test_macro_f1"],
        m4["macro_f1"]
    ]
})

results["Accuracy (%)"] = results["Accuracy"] * 100
results["Macro-F1 (%)"] = results["Macro-F1"] * 100

results.to_csv(
    OUTPUT / "model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print("=" * 65)

print(
    results[
        ["Model", "Accuracy (%)", "Macro-F1 (%)"]
    ].round(2).to_string(index=False)
)


# ==========================================
# PERFORMANCE COMPARISON GRAPH
# ==========================================

x = np.arange(len(results))
width = 0.34

fig, ax = plt.subplots(figsize=(11, 6))

bars1 = ax.bar(
    x - width / 2,
    results["Accuracy (%)"],
    width,
    label="Test Accuracy",
    color="#174E63"
)

bars2 = ax.bar(
    x + width / 2,
    results["Macro-F1 (%)"],
    width,
    label="Test Macro-F1",
    color="#087D73"
)

ax.bar_label(bars1, fmt="%.2f%%", padding=4)
ax.bar_label(bars2, fmt="%.2f%%", padding=4)

ax.set_title(
    "Arabic Dialect Identification - Model Comparison",
    fontsize=15,
    fontweight="bold"
)

ax.set_ylabel("Performance (%)")
ax.set_xticks(x)
ax.set_xticklabels(results["Model"])
ax.set_ylim(0, 100)

ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    OUTPUT / "model_comparison.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# LOAD FINAL ENSEMBLE TEST PREDICTIONS
# ==========================================

with zipfile.ZipFile(
    ROOT / "experiment3_reports.zip"
) as z:

    with z.open("test_predictions.csv") as f:

        predictions = pd.read_csv(
            f,
            dtype={"id": str}
        )

y_true = predictions["dialect"]
y_pred = predictions["predicted"]

labels = sorted(y_true.unique())

assert len(predictions) == 45823
assert predictions["id"].is_unique

assert set(y_pred).issubset(set(labels))

assert np.isclose(
    accuracy_score(y_true, y_pred),
    m4["accuracy"]
)

assert np.isclose(
    f1_score(y_true, y_pred, average="macro"),
    m4["macro_f1"]
)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_true,
    y_pred,
    labels=labels,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    OUTPUT / "ensemble_classification_report.csv"
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

fig, ax = plt.subplots(figsize=(16, 14))

ConfusionMatrixDisplay.from_predictions(
    y_true,
    y_pred,
    labels=labels,
    cmap="Blues",
    values_format="d",
    ax=ax,
    colorbar=True
)

ax.set_title(
    "Model 4 - Ensemble Test Confusion Matrix",
    fontsize=16,
    fontweight="bold"
)

ax.set_xlabel("Predicted Dialect")
ax.set_ylabel("Actual Dialect")

fig.tight_layout()

fig.savefig(
    OUTPUT / "ensemble_confusion_matrix.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\nBest Model: Ensemble")

print(f"Test Accuracy: {m4['accuracy']:.2%}")
print(f"Test Macro-F1: {m4['macro_f1']:.2%}")

print("\nEvaluation files saved to:")
print(OUTPUT)

print("\nFINAL EVALUATION COMPLETED SUCCESSFULLY")