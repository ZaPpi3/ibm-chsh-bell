"""
Plot the four-branch mechanism-refinement control: unitary, split, delay,
collapse, all from the single self-consistent 6-run batch produced by
hardware_noise_fingerprint_delay_control.py (all four branches submitted
together in every job, so no cross-batch physical-qubit mismatch is
possible here -- unlike the three-branch control, which was assembled
from two separate script invocations).
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

recs = [json.loads(l) for l in open(RESULTS_DIR / "hardware_noise_fingerprint_delay_control.jsonl")]
physical_qubits = recs[0]["physical_qubits"]
assert all(r["physical_qubits"] == physical_qubits for r in recs), "batch is not on a fixed qubit layout"

branches = ["unitary", "split", "delay", "collapse"]
colors = {"unitary": "#d62728", "split": "#2ca02c", "delay": "#9467bd", "collapse": "#1f77b4"}
data = {b: np.array([r["deviations"][b] for r in recs]) for b in branches}
N = len(recs)

fig, ax = plt.subplots(figsize=(8, 5))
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
                     "Split\n(2 blocks, 24-26 CZ,\nno measurement)",
                     "Delay\n(2 blocks + idle gap,\nno measurement)",
                     "Collapse\n(2 blocks, 24-26 CZ,\nWITH measurement)"])
ax.set_ylabel("Deviation from ideal entropy (bits)")
ax.set_title(f"Four-branch mechanism control (N={N}, physical qubits {physical_qubits})")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "noise_fingerprint_delay_control.pdf")
plt.close()

print(f"N runs: {N}  (physical qubits {physical_qubits})")
for b in branches:
    arr = data[b]
    print(f"{b}: mean={arr.mean():+.4f}  SEM={arr.std(ddof=1)/np.sqrt(N):.4f}")

d_du = data["delay"] - data["unitary"]
d_dc = data["delay"] - data["collapse"]
print(f"\ndelay - unitary: mean={d_du.mean():+.4f}  SEM={d_du.std(ddof=1)/np.sqrt(N):.4f}  "
      f"sigma={abs(d_du.mean())/(d_du.std(ddof=1)/np.sqrt(N)):.2f}")
print(f"delay - collapse: mean={d_dc.mean():+.4f}  SEM={d_dc.std(ddof=1)/np.sqrt(N):.4f}  "
      f"sigma={abs(d_dc.mean())/(d_dc.std(ddof=1)/np.sqrt(N)):.2f}")
print("Saved figures/noise_fingerprint_delay_control.pdf")
