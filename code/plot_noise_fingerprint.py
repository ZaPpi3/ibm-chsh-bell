"""
Plot the hardware noise fingerprint result logged by
hardware_noise_fingerprint.py (../results/hardware_noise_fingerprint.jsonl):
ideal vs. measured entropy for both branches, with bootstrap error bars
computed from the raw shot counts.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from qiskit.quantum_info import DensityMatrix, entropy as qi_entropy

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "hardware_noise_fingerprint.jsonl"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

record = json.loads(open(RESULTS_PATH).readline())


def reconstruct_entropy(expect):
    ex, ey, ez = expect["X"], expect["Y"], expect["Z"]
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    rho = (I + ex * X + ey * Y + ez * Z) / 2
    evals, evecs = np.linalg.eigh(rho)
    evals = np.clip(evals, 0, None)
    evals = evals / evals.sum()
    rho_phys = evecs @ np.diag(evals) @ evecs.conj().T
    return float(qi_entropy(DensityMatrix(rho_phys), base=2))


np.random.seed(0)
N_BOOT = 5000
boot = {"unitary": [], "collapse": []}
for branch in ["unitary", "collapse"]:
    counts = record["measured"][branch]["counts"]
    for _ in range(N_BOOT):
        expect = {}
        for basis in ["X", "Y", "Z"]:
            c = counts[basis]
            bitstrings = list(c.keys())
            ns = np.array(list(c.values()))
            total = ns.sum()
            resampled = np.random.multinomial(total, ns / total)
            e_val = sum(n * (1 if int(bs[0]) == 0 else -1) for bs, n in zip(bitstrings, resampled)) / total
            expect[basis] = e_val
        boot[branch].append(reconstruct_entropy(expect))

means = [np.mean(boot["unitary"]), np.mean(boot["collapse"])]
stds = [np.std(boot["unitary"]), np.std(boot["collapse"])]
ideal = [record["ideal_entropy"]["unitary"], record["ideal_entropy"]["collapse"]]

labels = ["Unitary\n(no measurement)", "Collapse\n(mid-circuit measurement)"]
x = np.arange(2)
width = 0.35

plt.figure(figsize=(7, 5))
plt.bar(x - width / 2, ideal, width, label="Ideal (noiseless sim.)", color="#7f7f7f")
plt.bar(x + width / 2, means, width, yerr=stds, capsize=5, label="Measured (ibm_marrakesh)", color="#1f77b4")
plt.xticks(x, labels)
plt.ylabel("Geometry-qubit reduced-state entropy (bits)")
plt.title("Hardware noise fingerprint: ideal vs. measured entropy")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "noise_fingerprint.pdf")
plt.close()

print(f"Unitary:  ideal={ideal[0]:.4f}  measured={means[0]:.4f}+/-{stds[0]:.4f}")
print(f"Collapse: ideal={ideal[1]:.4f}  measured={means[1]:.4f}+/-{stds[1]:.4f}")
print("Saved figures/noise_fingerprint.pdf")
