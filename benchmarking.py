from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
import numpy as np
import matplotlib.pyplot as plt

# 1. BUILD SURFACE CODE CIRCUIT
def surface_code_d3_logical_zero():
    qc = QuantumCircuit(9, 9)
    qc.h(0)
    qc.cx(0,1)
    qc.cx(0,2)
    qc.cx(0,3)
    qc.cx(0,4)
    qc.cx(0,5)
    qc.cx(0,6)
    qc.cx(0,7)
    qc.cx(0,8)
    qc.barrier()
    return qc

# 2. APPLY MEASUREMENT
def add_logical_measurement(qc):
    qc.measure(range(9), range(9))
    return qc

# 3. DEPOLARIZING NOISE MODEL
def make_noise_model(p):
    model = NoiseModel()
    single_qubit_error = depolarizing_error(p,1)
    two_qubit_error = depolarizing_error(p, 2)
    model.add_all_qubit_quantum_error(single_qubit_error, ['id', 'u1', 'u2', 'u3', 'x', 'y', 'z', 'h'])
    model.add_all_qubit_quantum_error(two_qubit_error, ['cx'])
    return model

# 4. SIMULATION FUNCTION
def simulate_circuit(qc, noise_model, shots = 2048, seed = 42):
    sim = AerSimulator(noise_model = noise_model)
    compiled = transpile(qc, sim)
    job = sim.run(compiled, shots = shots, seed_simulator = seed)
    result = job.result()
    return result. get_counts()

# 5. SIMPLE MAJORITY VOTE DECODER 
def logical_zero_fidelity(counts):
    total = sum(counts.values())
    correct = 0
    for outcome, count in counts.items():
        if outcome.count('1') < 5:  # majority 0s = assume logical 0
            correct += count
    return correct / total

# 6. BENCHMARKING LOOP 
error_rates = np.linspace(0.001, 0.1, 12)
fidelities = []

for idx, p in enumerate(error_rates):
    qc = surface_code_d3_logical_zero()
    qc = add_logical_measurement(qc)
    noise_model = make_noise_model(p)
    counts = simulate_circuit(qc, noise_model, shots=4096, seed=idx + 1)
    fidelity = logical_zero_fidelity(counts)
    fidelities.append(fidelity)
    print(f"Error rate {p:.3f} → Fidelity: {fidelity:.4f}")

# 7. PLOT RESULT 
plt.plot(error_rates, fidelities, marker='o', color='navy')
plt.xlabel("Physical Error Rate (depolarizing probability)")
plt.ylabel("Logical Fidelity")
plt.title("Distance-3 Surface Code: Decoder Benchmark")
plt.grid(True)
plt.tight_layout()
plt.show()
