"""
Plot the repeated CHSH run data logged by chsh_repeated.py
(../results/chsh_runs.jsonl) as a simple run-index vs. S scatter with the
classical bound, Tsirelson bound, and ensemble mean marked.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "chsh_runs.jsonl"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

records = [json.loads(line) for line in open(RESULTS_PATH)]
s_values = np.array([r["S"] for r in records])
backend = records[0]["backend"]

mean_s = s_values.mean()
std_s = s_values.std(ddof=1)

plt.figure(figsize=(8, 4.5))
plt.axhline(2.0, color="red", linestyle="--", linewidth=1, label="classical bound |S|=2")
plt.axhline(2 * np.sqrt(2), color="green", linestyle="--", linewidth=1, label=r"Tsirelson bound $2\sqrt{2}$")
plt.axhline(mean_s, color="C0", linestyle="-", linewidth=1.5, label=f"mean S = {mean_s:.4f}")
plt.fill_between(
    range(len(s_values)), mean_s - std_s, mean_s + std_s, color="C0", alpha=0.15,
    label=f"+/- 1 std dev ({std_s:.4f})",
)
plt.scatter(range(len(s_values)), s_values, color="C0", zorder=5, s=40)
plt.xlabel("Run index")
plt.ylabel("CHSH parameter S")
plt.title(f"{len(s_values)} repeated CHSH runs on {backend}")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / "chsh_repeated_runs.pdf")
plt.close()

print(f"N runs: {len(s_values)}")
print(f"Mean S: {mean_s:.4f}, std: {std_s:.4f}")
print(f"Saved figures/chsh_repeated_runs.pdf")
