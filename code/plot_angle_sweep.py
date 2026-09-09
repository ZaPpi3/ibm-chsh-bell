"""
Plot the angle-sweep data logged by angle_sweep.py (../results/angle_sweep.jsonl)
against the ideal E(0,b)=cos(b) curve.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "angle_sweep.jsonl"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

records = [json.loads(line) for line in open(RESULTS_PATH)]
b_deg = np.array([r["b_angle_deg"] for r in records])
E_meas = np.array([r["E"] for r in records])
E_ideal = np.array([r["E_ideal"] for r in records])
backend = records[0]["backend"]

theta = np.linspace(0, 360, 400)
ideal_curve = np.cos(np.radians(theta))

rmse = np.sqrt(np.mean((E_meas - E_ideal) ** 2))

plt.figure(figsize=(8, 4.5))
plt.plot(theta, ideal_curve, color="gray", linestyle="--", linewidth=1.5, label=r"ideal $E(0,b)=\cos b$")
plt.scatter(b_deg, E_meas, color="C0", zorder=5, s=45, label=f"measured ({backend})")
plt.xlabel(r"Bob's measurement angle $b$ (degrees), Alice fixed at $a=0$")
plt.ylabel(r"Correlator $E(0,b)$")
plt.title(f"Angle sweep on real hardware (RMSE = {rmse:.4f})")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig(FIG_DIR / "angle_sweep.pdf")
plt.close()

print(f"RMSE: {rmse:.4f}")
print("Saved figures/angle_sweep.pdf")
