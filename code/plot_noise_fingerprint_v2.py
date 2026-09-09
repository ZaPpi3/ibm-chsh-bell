"""
Plot the corrected (geometry qubit = circuit qubit 0, physical-layout-
pinned) noise fingerprint result: the 5-run fixed-qubit batch from
hardware_noise_fingerprint_v2_repeated.jsonl as a strip plot showing
run-to-run consistency.

Only the fixed-qubit batch is plotted, not the single exploratory run
that preceded it -- that run's transpiler picked a DIFFERENT physical
qubit for the geometry role than the batch did (an unpinned "least busy"
re-selection between separate script invocations, the same situation as
CHSH's two exploratory runs vs. its ten-run batch), so it is reported
separately in the paper text rather than pooled into this statistic.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

records = [json.loads(line) for line in open(RESULTS_DIR / "hardware_noise_fingerprint_v2_repeated.jsonl")]
physical_qubits = records[0]["physical_qubits"]
assert all(r["physical_qubits"] == physical_qubits for r in records), "batch is not on a fixed qubit layout"

unitary_dev = np.array([r["unitary_deviation"] for r in records])
collapse_dev = np.array([r["collapse_deviation"] for r in records])
N = len(unitary_dev)

fig, ax = plt.subplots(figsize=(7, 5))
x_positions = [0, 1]
for i, (arr, color) in enumerate([(unitary_dev, "#d62728"), (collapse_dev, "#1f77b4")]):
    jitter = (np.random.RandomState(0).rand(N) - 0.5) * 0.15
    ax.scatter(np.full(N, x_positions[i]) + jitter, arr, color=color, alpha=0.7, zorder=3,
               label=f"individual runs (N={N})" if i == 0 else None)
    mean = arr.mean()
    sem = arr.std(ddof=1) / np.sqrt(N)
    ax.errorbar([x_positions[i]], [mean], yerr=[sem], fmt="D", color="black", capsize=6,
                markersize=8, zorder=4, label="mean +/- SEM" if i == 0 else None)

ax.axhline(0, color="gray", linestyle="--", linewidth=1)
ax.set_xticks(x_positions)
ax.set_xticklabels(["Unitary branch", "Collapse branch"])
ax.set_ylabel("Deviation from ideal entropy (bits)")
ax.set_title(f"Corrected noise fingerprint, fixed-qubit batch (N={N}, physical qubits {physical_qubits})")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "noise_fingerprint_v2.pdf")
plt.close()

print(f"N runs: {N}  (physical qubits {physical_qubits})")
print(f"Unitary deviation:  mean={unitary_dev.mean():+.4f}  SEM={unitary_dev.std(ddof=1)/np.sqrt(N):.4f}")
print(f"Collapse deviation: mean={collapse_dev.mean():+.4f}  SEM={collapse_dev.std(ddof=1)/np.sqrt(N):.4f}")
gap = np.array([r["gap_measured"] for r in records])
print(f"Gap: mean={gap.mean():+.4f}  SEM={gap.std(ddof=1)/np.sqrt(N):.4f}")
print("Saved figures/noise_fingerprint_v2.pdf")
