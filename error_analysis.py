from pathlib import Path
import zipfile
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent

# Load Model 4 test predictions
with zipfile.ZipFile(ROOT / "experiment3_reports.zip") as z:
    with z.open("test_predictions.csv") as f:
        predictions = pd.read_csv(f, dtype={"id": str})

# Load original test sentences
test = pd.read_csv(
    ROOT / "preprocessing output" / "test.csv",
    dtype={"id": str}
)

assert predictions["id"].is_unique
assert test["id"].is_unique

# Match predictions with original text
results = predictions.merge(
    test[["id", "text"]],
    on="id",
    how="left",
    validate="one_to_one"
)

assert results["text"].notna().all()

# Extract incorrect predictions
errors = results[
    results["dialect"] != results["predicted"]
].copy()

# Calculate statistics
accuracy = (
    results["dialect"] == results["predicted"]
).mean()

print("Total test samples:", len(results))
print("Correct predictions:", len(results) - len(errors))
print("Incorrect predictions:", len(errors))
print(f"Test accuracy: {accuracy * 100:.2f}%")

# Identify common dialect confusions
confusions = (
    errors.groupby(["dialect", "predicted"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

print("\nTop 10 dialect confusions:")
print(confusions.head(10).to_string(index=False))

# Select 20 diverse misclassified examples
groups = list(
    errors.groupby(["dialect", "predicted"])
)

rng = np.random.default_rng(42)
selected = []

for i in rng.permutation(len(groups))[:20]:
    group = groups[i][1]
    selected.append(group.sample(1, random_state=42))

review = pd.concat(selected, ignore_index=True)

if len(review) < 20:
    remaining = errors[
        ~errors["id"].isin(review["id"])
    ]
    review = pd.concat([
        review,
        remaining.sample(
            20 - len(review),
            random_state=42
        )
    ], ignore_index=True)

review = review[
    ["id", "text", "dialect", "predicted"]
].copy()

review["error_type"] = ""
review["explanation"] = ""

# Save results
output = ROOT / "error_analysis"
output.mkdir(exist_ok=True)

errors.to_csv(
    output / "all_misclassified.csv",
    index=False,
    encoding="utf-8-sig"
)

confusions.to_csv(
    output / "dialect_confusions.csv",
    index=False,
    encoding="utf-8-sig"
)

review.to_csv(
    output / "error_review_20.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n20 examples selected successfully.")
print("Output directory:", output)