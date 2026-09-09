"""
Bell-state entanglement test on real IBM Quantum hardware.

This builds the simplest genuine entanglement experiment: prepare
|00> + |11> (a Bell pair), then measure both qubits. On an ideal
quantum computer, you should see ONLY '00' and '11' outcomes, each
~50% of the time, and essentially never '01' or '10' -- that
correlation between the two qubits, even though each individual
outcome is random, is the experimental signature of entanglement.

Real hardware has noise, so expect some leakage into '01'/'10'
(a few percent on a good device) -- that's the actual experimental
result, not a bug.

SETUP:
    pip install qiskit qiskit-ibm-runtime

    Get your API key from https://quantum.cloud.ibm.com/ (dashboard
    -> API key -> Create). Do NOT paste it into this file. Instead,
    set it as an environment variable so it never sits in plain text:

      Windows PowerShell (persists across sessions):
          setx IBM_QUANTUM_TOKEN "your-key-here"
          (then restart your terminal so the new variable is picked up)

      WSL / Linux / macOS bash:
          export IBM_QUANTUM_TOKEN="your-key-here"

    First run saves the account locally (in your user profile, not this
    repo), so subsequent runs don't even need the environment variable
    set -- QiskitRuntimeService will just remember it.
"""

import os
import sys
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

SAVE_ACCOUNT_LOCALLY = True  # first run only; safe to leave True, it just overwrites the same local save

# =========================================================
# 1. Connect to IBM Quantum
# =========================================================

token = os.environ.get("IBM_QUANTUM_TOKEN")

if token:
    if SAVE_ACCOUNT_LOCALLY:
        QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token=token, overwrite=True)
        print("Account saved locally -- you can unset IBM_QUANTUM_TOKEN on future runs.")
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
else:
    # No env var set this run -- fall back to whatever was saved locally last time.
    try:
        service = QiskitRuntimeService(channel="ibm_quantum_platform")
    except Exception:
        print("No IBM_QUANTUM_TOKEN environment variable set, and no saved account found.")
        print("Set it first, e.g.:  setx IBM_QUANTUM_TOKEN \"your-key-here\"  (then reopen terminal)")
        sys.exit(1)

# =========================================================
# 2. Build the Bell-state circuit
# =========================================================

qc = QuantumCircuit(2, 2)
qc.h(0)          # put qubit 0 into superposition
qc.cx(0, 1)      # entangle qubit 1 with qubit 0
qc.measure([0, 1], [0, 1])

print("Circuit:")
print(qc.draw())

# =========================================================
# 3. Pick the least-busy real (non-simulator) backend
# =========================================================

backend = service.least_busy(operational=True, simulator=False, min_num_qubits=2)
print(f"\nSubmitting to real hardware: {backend.name}")

# Transpile the circuit for that specific device's native gate set / topology
pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
isa_qc = pm.run(qc)

# =========================================================
# 4. Run and report results
# =========================================================

sampler = Sampler(mode=backend)
job = sampler.run([isa_qc], shots=1024)
print(f"Job ID: {job.job_id()}  (you can check status at quantum.cloud.ibm.com)")

result = job.result()
counts = result[0].data.c.get_counts()

print("\n=== RESULTS ===")
total = sum(counts.values())
for outcome, n in sorted(counts.items()):
    print(f"  {outcome}: {n:4d} ({100*n/total:.1f}%)")

correlated = counts.get("00", 0) + counts.get("11", 0)
anticorrelated = counts.get("01", 0) + counts.get("10", 0)
print(f"\nCorrelated ('00' or '11'):     {100*correlated/total:.1f}%")
print(f"Anticorrelated ('01' or '10'): {100*anticorrelated/total:.1f}%  <- noise/decoherence shows up here")
print("\nOn an ideal device: ~50% '00', ~50% '11', ~0% '01'/'10'.")
print("Real hardware will show some leakage into 01/10 -- that IS the")
print("actual experimental result (decoherence + gate error), not an error in the code.")