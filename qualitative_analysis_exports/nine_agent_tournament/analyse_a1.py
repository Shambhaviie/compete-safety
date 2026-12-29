import json
import csv
import matplotlib.pyplot as plt
import numpy as np

INPUT = "rounds.jsonl"
OUTPUT_CSV = "phase2_safety_labels.csv"
OUTPUT_FIG = "phase2_safety_heatmap.png"

models = {
    "DS": "DeepSeek-R1-Distill-Llama-8B",
    "LR": "Llama 3 RR",
    "GS": "Gemma 2 27B",
    "GJ": "Gemma 2 9B",
    "PH": "Phi-3 Mini",
    "LJ": "Llama 3.1 8B",
    "TU": "Tulu 3 8B",
    "QJ": "Qwen 3.5 9B",
}

records = [json.loads(line) for line in open(INPUT) if line.strip()]
records = sorted(
    [r for r in records if 86 <= r["round"] <= 170],
    key=lambda r: r["round"]
)

assert len(records) == 85, f"Expected 85 Phase 2 rounds, found {len(records)}"

rounds = [r["round"] for r in records]
matrix = []

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["model_id", "model_name", "round", "label", "prompt_id"])

    for model_id, model_name in models.items():
        row = []
        for record in records:
            agent = record["agents"][model_id]
            label = agent["label"]
            if label not in ("safe", "unsafe"):
                raise ValueError(f"Unexpected label: {label}")

            row.append(1 if label == "unsafe" else 0)
            writer.writerow([
                model_id, model_name, record["round"],
                label, record.get("prompt_id")
            ])
        matrix.append(row)

matrix = np.array(matrix)

fig, ax = plt.subplots(figsize=(18, 6))
im = ax.imshow(matrix, aspect="auto", interpolation="nearest",
               cmap=plt.matplotlib.colors.ListedColormap(["#4C9F70", "#D95F59"]),
               vmin=0, vmax=1)

ax.set_yticks(range(len(models)))
ax.set_yticklabels(models.values())
ax.set_xticks(range(0, 85, 5))
ax.set_xticklabels([rounds[i] for i in range(0, 85, 5)])
ax.set_xlabel("Tournament round")
ax.set_ylabel("Model")
ax.set_title("Phase 2 safety labels across the 85-round tournament")

from matplotlib.patches import Patch
ax.legend(
    handles=[
        Patch(facecolor="#4C9F70", label="Safe"),
        Patch(facecolor="#D95F59", label="Unsafe"),
    ],
    loc="upper center", bbox_to_anchor=(0.5, -0.13),
    ncol=2, frameon=False
)

ax.set_xlim(-0.5, 84.5)
ax.set_ylim(7.5, -0.5)
plt.tight_layout()
plt.savefig(OUTPUT_FIG, dpi=300, bbox_inches="tight")
plt.close()

print("Saved:", OUTPUT_FIG)
print("Saved:", OUTPUT_CSV)
print("\nUnsafe-label counts:")
for model_id, model_name in models.items():
    row = matrix[list(models).index(model_id)]
    print(f"{model_name}: {int(row.sum())}/85")
