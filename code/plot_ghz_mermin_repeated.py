"""
Plot the repeated GHZ/Mermin run data logged by ghz_mermin_repeated.py
(../results/ghz_mermin_repeated.jsonl) as a run-index vs. M scatter with
the classical bound, quantum maximum, and ensemble mean marked -- the
same treatment plot_chsh_runs.py gave the CHSH result.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "ghz_mermin_repeated.jsonl"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

records = [json.loads(line) for line in open(RESULTS_PATH)]
m_values = np.array([r["M"] for r in records])
backend = records[0]["backend"]
physical_qubits = records[0]["physical_qubits"]

mean_m = m_values.mean()
std_m = m_values.std(ddof=1)
sem_m = std_m / np.sqrt(len(m_values))

plt.figure(figsize=(8, 4.5))
plt.axhline(2.0, color="red", linestyle="--", linewidth=1, label="classical bound |M|=2")
plt.axhline(4.0, color="green", linestyle="--", linewidth=1, label="quantum maximum |M|=4")
plt.axhline(mean_m, color="C0", linestyle="-", linewidth=1.5, label=f"mean M = {mean_m:.4f}")
plt.fill_between(
    range(len(m_values)), mean_m - std_m, mean_m + std_m, color="C0", alpha=0.15,
    label=f"+/- 1 std dev ({std_m:.4f})",
)
plt.scatter(range(len(m_values)), m_values, color="C0", zorder=5, s=40)
plt.xlabel("Run index")
plt.ylabel("Mermin parameter M")
plt.title(f"{len(m_values)} repeated GHZ/Mermin runs on {backend} (qubits {physical_qubits})")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / "ghz_mermin_repeated.pdf")
plt.close()

print(f"N runs: {len(m_values)}")
print(f"Mean M: {mean_m:.4f}, SEM: {sem_m:.4f}, std: {std_m:.4f}")
print(f"Saved figures/ghz_mermin_repeated.pdf")
