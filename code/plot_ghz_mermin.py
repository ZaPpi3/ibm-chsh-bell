"""
Plot the GHZ/Mermin result logged by ghz_mermin_test.py
(../results/ghz_mermin.jsonl) as a simple bar comparison against the
classical and quantum bounds.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "ghz_mermin.jsonl"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

record = json.loads(open(RESULTS_PATH).readline())
M = abs(record["M"])
backend = record["backend"]

labels = ["Classical bound", f"Measured |M|\n({backend})", "Quantum maximum"]
values = [2.0, M, 4.0]
colors = ["#d62728", "#1f77b4", "#2ca02c"]

plt.figure(figsize=(6, 4.5))
bars = plt.bar(labels, values, color=colors, width=0.6)
for bar, v in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width() / 2, v + 0.05, f"{v:.3f}", ha="center", fontsize=10)
plt.ylabel("|M| (Mermin parameter)")
plt.ylim(0, 4.5)
plt.title(f"Mermin inequality: measured vs. bounds ({100*M/4:.1f}% of quantum max)")
plt.tight_layout()
plt.savefig(FIG_DIR / "ghz_mermin_summary.pdf")
plt.close()

print(f"|M| = {M:.4f} ({100*M/4:.1f}% of quantum maximum)")
print("Saved figures/ghz_mermin_summary.pdf")
