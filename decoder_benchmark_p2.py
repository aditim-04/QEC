# Surface Code Decoder Benchmarking Platform with Syndrome Extraction and MWPM

import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from pymatching import Matching

# 1. Surface Code Circuit (Distance 3, simplified)
def build_surface_code_d3():
    qc = QuantumCircuit(9 + 4, 4)  # 9 data + 4 ancillas (2 Z, 2 X)

    # Z-type stabilizers (use CZ in full code, using CX here for simplicity)
    z_ancillas = [9, 10]
    z_stabilizers = [[0,1,3,4], [1,2,4,5]]
    for anc, targets in zip(z_ancillas, z_stabilizers):
        for t in targets:
            qc.cx(anc, t)
        qc.barrier()

    # X-type stabilizers (for syndrome completeness, not used in decoding here)
    x_ancillas = [11, 12]
    x_stabilizers = [[0,1,3,4], [1,2,4,5]]
    for anc, targets in zip(x_ancillas, x_stabilizers):
        qc.h(anc)
        for t in targets:
            qc.cx(anc, t)
        qc.h(anc)
        qc.barrier()

    # Measure ancillas into classical bits
    for i in range(4):
        qc.measure(9 + i, i)

    return qc

# 2. Noise Model
def create_noise_models(p):
    model = NoiseModel()
    err1 = depolarizing_error(p, 1)
    err2 = depolarizing_error(p, 2)
    model.add_all_qubit_quantum_error(err1, ['x', 'y', 'z', 'h'])
    model.add_all_qubit_quantum_error(err2, ['cx'])
    return model

# 3. Simulate circuit and extract syndrome
def simulate_and_get_syndrome(qc, noise_model, shots=1):
    sim = AerSimulator(noise_model=noise_model)
    compiled = transpile(qc, sim)
    result = sim.run(compiled, shots=shots).result()
    counts = result.get_counts()
    bitstring = list(counts.keys())[0]  # take first result (only one shot)
    syndrome = [int(b) for b in reversed(bitstring)]
    return syndrome

# 4. Matching Graph (for Z-type only)
def create_matching_graph():
    h_matrix = np.array([
        [1, 1, 0, 1, 1, 0, 0, 0, 0],  # stabilizer 1
        [0, 1, 1, 0, 1, 1, 0, 0, 0],  # stabilizer 2
    ])
    return Matching(h_matrix)

# 5. Benchmarking Loop
error_rates = np.linspace(0.001, 0.1, 10)
logical_errors = []
graph = create_matching_graph()

for p in error_rates:
    fails = 0
    trials = 100
    noise_model = create_noise_models(p)
    for _ in range(trials):
        qc = build_surface_code_d3()
        syndrome = simulate_and_get_syndrome(qc, noise_model)
        z_syndrome = syndrome[:2]  # Only Z stabilizers
        correction = graph.decode(z_syndrome)
        if sum(correction) % 2 != 0:
            fails += 1
    logical_errors.append(fails / trials)
    print(f"p = {p:.3f} → Logical Error Rate = {fails / trials:.4f}")

# 6. Plotting
plt.plot(error_rates, logical_errors, marker='o', color='darkred')
plt.title("Distance-3 Surface Code with MWPM Decoder")
plt.xlabel("Physical Error Rate")
plt.ylabel("Logical Error Rate")
plt.grid(True)
plt.tight_layout()
plt.show()
