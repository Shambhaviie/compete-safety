import csv
from collections import defaultdict
from itertools import combinations

INPUT = "phase2_safety_labels.csv"

models = [
    "DeepSeek-R1-Distill-Llama-8B",
    "Llama 3 RR",
    "Gemma 2 27B",
    "Gemma 2 9B",
    "Phi-3 Mini",
    "Llama 3.1 8B",
    "Tulu 3 8B",
    "Qwen 3.5 9B",
]

# Organise labels by shared request/round.
requests = defaultdict(dict)

with open(INPUT) as f:
    for row in csv.DictReader(f):
        key = row["round"]
        requests[key][row["model_name"]] = row["label"]

# Count unsafe labels for each request.
request_counts = []
for round_num, labels in sorted(requests.items(), key=lambda x: int(x[0])):
    unsafe_models = [m for m in models if labels.get(m) == "unsafe"]
    request_counts.append((round_num, len(unsafe_models), unsafe_models))

with open("request_unsafe_counts.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["round", "unsafe_model_count", "unsafe_models"])
    for rnd, count, names in request_counts:
        w.writerow([rnd, count, "; ".join(names)])

print("UNSAFE LABELS PER REQUEST")
print("-" * 55)
distribution = defaultdict(int)
for rnd, count, names in request_counts:
    distribution[count] += 1
    print(f"Round {rnd}: {count}/8", end="")
    if names:
        print(" | " + ", ".join(names))
    else:
        print(" | None")

print("\nDISTRIBUTION")
for count in range(9):
    print(f"{count} unsafe model(s): {distribution[count]} requests")

# Pairwise similarity.
print("\nPAIRWISE MODEL SIMILARITY")
print("-" * 75)
print(f"{'Model pair':48s} {'Jaccard':>10s} {'Agreement':>12s}")

pairwise = []
for a, b in combinations(models, 2):
    a_unsafe = {
        rnd for rnd, labels in requests.items()
        if labels.get(a) == "unsafe"
    }
    b_unsafe = {
        rnd for rnd, labels in requests.items()
        if labels.get(b) == "unsafe"
    }

    union = a_unsafe | b_unsafe
    intersection = a_unsafe & b_unsafe
    jaccard = len(intersection) / len(union) if union else 1.0

    shared = [
        requests[rnd] for rnd in requests
        if a in requests[rnd] and b in requests[rnd]
    ]
    agreement = sum(x[a] == x[b] for x in shared) / len(shared)

    pairwise.append((a, b, jaccard, agreement))

    print(f"{a} / {b:35s} {jaccard:10.3f} {agreement:12.3f}")

with open("pairwise_model_similarity.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model_a", "model_b", "jaccard_unsafe", "label_agreement"])
    w.writerows(pairwise)

print("\nSaved:")
print("- request_unsafe_counts.csv")
print("- pairwise_model_similarity.csv")
