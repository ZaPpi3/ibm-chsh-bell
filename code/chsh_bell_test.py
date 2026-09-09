"""
CHSH Bell inequality test on real IBM Quantum hardware.

This measures the SAME entangled pair (H + CX -> Bell state) at four
different combinations of measurement angles, and combines the results
into a single number, S. Any theory obeying local realism (i.e. any
classical hidden-variable theory, deterministic or not, as long as it's
LOCAL) is mathematically bounded to |S| <= 2. Quantum mechanics predicts
|S| can reach 2*sqrt(2) ~= 2.828 (the "Tsirelson bound").

Measuring |S| > 2 on real hardware is a genuine, quantitative violation
of local realism -- not just "these two qubits are correlated," but "no
theory where each qubit carries its own local, pre-determined properties
can reproduce this number, full stop."

SETUP: same as ibm_bell_test.py -- set IBM_QUANTUM_TOKEN as an
environment variable first (see that script's docstring for exact
commands), then just run this one.
"""

import os
import sys
import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

SAVE_ACCOUNT_LOCALLY = True

# =========================================================
# 1. Connect to IBM Quantum
# =========================================================

token = os.environ.get("IBM_QUANTUM_TOKEN")

if token:
    if SAVE_ACCOUNT_LOCALLY:
        QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token=token, overwrite=True)
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
else:
    try:
        service = QiskitRuntimeService(channel="ibm_quantum_platform")
    except Exception:
        print("No IBM_QUANTUM_TOKEN environment variable set, and no saved account found.")
        sys.exit(1)

# =========================================================
# 2. Build the four CHSH circuits
#
# Standard optimal angle choice for maximal violation:
#   Alice (qubit 0): a0 = 0,      a1 = pi/2
#   Bob   (qubit 1): b0 = pi/4,   b1 = -pi/4
#
# Each circuit prepares the same Bell state, then rotates each qubit's
# measurement basis by the chosen angle before measuring in Z.
# =========================================================

def build_chsh_circuit(a_angle, b_angle):
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(-a_angle, 0)
    qc.ry(-b_angle, 1)
    qc.measure([0, 1], [0, 1])
    return qc

a0, a1 = 0, np.pi / 2
b0, b1 = np.pi / 4, -np.pi / 4

angle_pairs = [
    ("a0b0", a0, b0),
    ("a0b1", a0, b1),
    ("a1b0", a1, b0),
    ("a1b1", a1, b1),
]

circuits = {label: build_chsh_circuit(a, b) for label, a, b in angle_pairs}

print("Example circuit (a0, b0):")
print(circuits["a0b0"].draw())

# =========================================================
# 3. Transpile all four for the chosen backend and submit together
# =========================================================

backend = service.least_busy(operational=True, simulator=False, min_num_qubits=2)
print(f"\nSubmitting to real hardware: {backend.name}")

pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
isa_circuits = [pm.run(circuits[label]) for label, _, _ in angle_pairs]

sampler = Sampler(mode=backend)
job = sampler.run(isa_circuits, shots=2048)
print(f"Job ID: {job.job_id()}  (check status at quantum.cloud.ibm.com)")

result = job.result()

# =========================================================
# 4. Compute the correlator E(a,b) for each angle pair, then S
#
# E(a,b) = ( N(00) + N(11) - N(01) - N(10) ) / N_total
# =========================================================

E = {}
print("\n=== Per-angle-pair results ===")
for i, (label, a, b) in enumerate(angle_pairs):
    counts = result[i].data.c.get_counts()
    total = sum(counts.values())
    n00 = counts.get("00", 0)
    n11 = counts.get("11", 0)
    n01 = counts.get("01", 0)
    n10 = counts.get("10", 0)
    e_val = (n00 + n11 - n01 - n10) / total
    E[label] = e_val
    print(f"  {label}  (a={a:.3f}, b={b:.3f}):  counts={counts}  E={e_val:+.4f}")

S = E["a0b0"] + E["a0b1"] + E["a1b0"] - E["a1b1"]

print("\n=== CHSH RESULT ===")
print(f"S = E(a0,b0) + E(a0,b1) + E(a1,b0) - E(a1,b1) = {S:.4f}")
print(f"|S| = {abs(S):.4f}")
print()
print("Classical/local-realistic bound:  |S| <= 2")
print("Quantum mechanical maximum:       |S| <= 2*sqrt(2) ~= 2.828  (Tsirelson bound)")
print()
if abs(S) > 2:
    print(f">> VIOLATION CONFIRMED: |S| = {abs(S):.4f} > 2.")
    print("   No local hidden-variable theory can reproduce this result.")
    print(f"   You are at {100*abs(S)/(2*np.sqrt(2)):.1f}% of the maximum quantum violation")
    print("   (real hardware noise keeps you below the ideal 2.828).")
else:
    print(f">> |S| = {abs(S):.4f} did not exceed 2 this run -- likely too much hardware noise")
    print("   this time; worth re-running, since queue/calibration varies run to run.")