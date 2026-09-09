"""
Plot the mechanism control experiment: unitary (1 block, 12-14 CZ, no
measurement) vs. split (2 blocks, 24-26 CZ, no measurement) vs. collapse
(2 blocks, 24-26 CZ, WITH mid-circuit measurement), across a fixed-qubit
batch of 5 hardware sessions.

Only the fixed-qubit batch (hardware_noise_fingerprint_control_repeated.py's
5 runs, all on the same physical layout) is plotted -- the single
exploratory run that preceded it landed on a different physical-qubit
layout (an unpinned "least busy" re-selection between separate script
invocations) and is reported separately in the paper text, the same
treatment CHSH's exploratory runs get relative to its ten-run batch.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

all_recs = [json.loads(l) for l in open(RESULTS_DIR / "hardware_noise_fingerprint_control.jsonl")]
by_qubits = {}
for r in all_recs:
    by_qubits.setdefault(tuple(r["physical_qubits"]), []).append(r)
physical_qubits, recs = max(by_qubits.items(), key=lambda kv: len(kv[1]))

branches = ["unitary", "split", "collapse"]
colors = {"unitary": "#d62728", "split": "#2ca02c", "collapse": "#1f77b4"}
data = {b: np.array([r[f"{b}_deviation"] for r in recs]) for b in branches}
N = len(recs)

fig, ax = plt.subplots(figsize=(7, 5))
x_positions = {b: i for i, b in enumerate(branches)}
for b in branches:
    arr = data[b]
    jitter = (np.random.RandomState(0).rand(N) - 0.5) * 0.15
    ax.scatter(np.full(N, x_positions[b]) + jitter, arr, color=colors[b], alpha=0.7, zorder=3,
               label=f"individual runs (N={N})" if b == "unitary" else None)
    mean = arr.mean()
    sem = arr.std(ddof=1) / np.sqrt(N)
    ax.errorbar([x_positions[b]], [mean], yerr=[sem], fmt="D", color="black", capsize=6,
                markersize=8, zorder=4, label="mean +/- SEM" if b == "unitary" else None)

ax.axhline(0, color="gray", linestyle="--", linewidth=1)
ax.set_xticks(list(x_positions.values()))
ax.set_xticklabels(["Unitary\n(1 block, 12-14 CZ,\nno measurement)",
                     "Split control\n(2 blocks, 24-26 CZ,\nno measurement)",
                     "Collapse\n(2 blocks, 24-26 CZ,\nWITH measurement)"])
ax.set_ylabel("Deviation from ideal entropy (bits)")
ax.set_title(f"Mechanism control, fixed-qubit batch (N={N}, physical qubits {list(physical_qubits)})")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "noise_fingerprint_control.pdf")
plt.close()

print(f"N runs: {N}  (physical qubits {list(physical_qubits)})")
for b in branches:
    arr = data[b]
    print(f"{b}: mean={arr.mean():+.4f}  SEM={arr.std(ddof=1)/np.sqrt(N):.4f}")

d_su = data["split"] - data["unitary"]
d_sc = data["split"] - data["collapse"]
print(f"\nsplit - unitary: mean={d_su.mean():+.4f}  SEM={d_su.std(ddof=1)/np.sqrt(N):.4f}  "
      f"sigma={abs(d_su.mean())/(d_su.std(ddof=1)/np.sqrt(N)):.2f}")
print(f"split - collapse: mean={d_sc.mean():+.4f}  SEM={d_sc.std(ddof=1)/np.sqrt(N):.4f}  "
      f"sigma={abs(d_sc.mean())/(d_sc.std(ddof=1)/np.sqrt(N)):.2f}")
print("Saved figures/noise_fingerprint_control.pdf")
