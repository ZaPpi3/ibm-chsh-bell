"""
Combines the original single-run noise fingerprint result with the
repeated-run batch into one figure showing run-to-run consistency: a
strip plot of unitary excess entropy and collapse deficit entropy across
all independent hardware sessions, plus the combined mean +/- SEM.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

IDEAL = {"unitary": 0.6067, "collapse": 0.7686}

# original single run
orig = json.loads(open(RESULTS_DIR / "hardware_noise_fingerprint.jsonl").readline())
excess_all = [orig["measured"]["unitary"]["entropy"] - IDEAL["unitary"]]
deficit_all = [orig["measured"]["collapse"]["entropy"] - IDEAL["collapse"]]

# repeated runs
for line in open(RESULTS_DIR / "hardware_noise_fingerprint_repeated.jsonl"):
    rec = json.loads(line)
    excess_all.append(rec["unitary_excess_entropy"])
    deficit_all.append(rec["collapse_deficit_entropy"])

excess_all = np.array(excess_all)
deficit_all = np.array(deficit_all)
N = len(excess_all)

fig, ax = plt.subplots(figsize=(7, 5))
x_positions = [0, 1]
for i, (arr, label, color) in enumerate([(excess_all, "Unitary branch\n(excess entropy)", "#d62728"),
                                          (deficit_all, "Collapse branch\n(entropy deficit)", "#1f77b4")]):
    jitter = (np.random.RandomState(0).rand(N) - 0.5) * 0.15
    ax.scatter(np.full(N, x_positions[i]) + jitter, arr, color=color, alpha=0.7, zorder=3,
               label=f"individual runs (N={N})" if i == 0 else None)
    mean = arr.mean()
    sem = arr.std(ddof=1) / np.sqrt(N)
    ax.errorbar([x_positions[i]], [mean], yerr=[sem], fmt="D", color="black", capsize=6,
                markersize=8, zorder=4, label="mean +/- SEM" if i == 0 else None)

ax.axhline(0, color="gray", linestyle="--", linewidth=1)
ax.set_xticks(x_positions)
ax.set_xticklabels(["Unitary branch\n(excess entropy)", "Collapse branch\n(entropy deficit)"])
ax.set_ylabel("Deviation from ideal entropy (bits)")
ax.set_title(f"Noise fingerprint deviation across {N} independent hardware sessions")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "noise_fingerprint_repeated.pdf")
plt.close()

print(f"N runs: {N}")
print(f"Unitary excess:   mean={excess_all.mean():+.4f}  SEM={excess_all.std(ddof=1)/np.sqrt(N):.4f}")
print(f"Collapse deficit: mean={deficit_all.mean():+.4f}  SEM={deficit_all.std(ddof=1)/np.sqrt(N):.4f}")
print("Saved figures/noise_fingerprint_repeated.pdf")
