import numpy as np
import matplotlib.pyplot as plt
import stim

circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_z",
    distance=5,
    rounds=10,
    after_clifford_depolarization=0.001
)
sampler = circuit.compile_detector_sampler()
detections = sampler.sample(100)  # shape: [shots, detectors]

# Save for later visualizing or decoding

def inject_leakage_flags(num_shots, num_qubits, p_leak):
    leakage_flags = []
    for _ in range(num_shots):
        leaks = np.random.rand(num_qubits) < p_leak
        leakage_flags.append(leaks)
    return leakage_flags


def simulate_logical_fidelity_postselect(detections, leakage_flags):
    """Estimate logical fidelity by discarding bad runs."""
    good_shots = []
    for shot, leaks in zip(detections, leakage_flags):
        if not np.any(leaks):
            good_shots.append(shot)
    logical_zero = np.zeros_like(good_shots[0])
    correct = [np.array_equal(s, logical_zero) for s in good_shots]
    return sum(correct) / len(good_shots)

num_shots = 100
num_qubits = 25  # for distance-3 surface code
p_leak = 0.05

leakage_flags = inject_leakage_flags(num_shots, num_qubits, p_leak)
for i, leak in enumerate(leakage_flags[:10]):
    print(f"Shot {i}: Leaked Qubits: {np.where(leak)[0]}")

num_leaked_shots = sum(np.any(leak) for leak in leakage_flags)
print(f"{num_leaked_shots} / {len(leakage_flags)} shots had at least one leaked qubit")


clean_detections = [
    shot for shot, leak in zip(detections, leakage_flags)
    if not np.any(leak)
]

print(f"Kept {len(clean_detections)} / {num_shots} shots after post-selection")


#-----Logical fidelity from clean detections----

def logical_fidelity_from_detections(detection_shots):
    """Estimate logical fidelity from a list or array of detection outcomes."""
    if len(detection_shots) == 0:
        return 0.0
    logical_zero = np.zeros_like(detection_shots[0])
    correct = [np.array_equal(d, logical_zero) for d in detection_shots]
    return sum(correct) / len(correct)

fidelity_postselect = logical_fidelity_from_detections(clean_detections)
print(f"Logical fidelity (post-selected): {fidelity_postselect:.3f}")

#-----Correction logic for leakage----
'''Instead of rejecting shots with leakage, try a simple strategy:

If a qubit leaks, pretend it outputs random syndrome bits (simulate more errors).
Keep those shots, and decode them anyway.'''
def randomly_flip_detections_on_leakage(detections, leakage_flags):
    corrected_dets = []
    for shot, leak in zip(detections, leakage_flags):
        noisy_shot = shot.copy()
        if np.any(leak):
            noise = np.random.randint(0, 2, size=noisy_shot.shape).astype(bool)
            noisy_shot ^= noise
        corrected_dets.append(noisy_shot)
    return corrected_dets

corrected_detections = randomly_flip_detections_on_leakage(detections, leakage_flags)
fidelity_correction = logical_fidelity_from_detections(corrected_detections)
print(f"Logical fidelity (reset/correction): {fidelity_correction:.3f}")

#----Plot----
p_vals = np.linspace(0.0, 0.1, 10)
f_post = []
f_correct = []

for p in p_vals:
    leakage_flags = inject_leakage_flags(num_shots=100, num_qubits=9, p_leak=p)
    detections = circuit.compile_detector_sampler().sample(100)

    # Post-selected
    clean_dets = [d for d, l in zip(detections, leakage_flags) if not np.any(l)]
    f_post.append(logical_fidelity_from_detections(clean_dets))

    # Reset/correction
    corrected_dets = randomly_flip_detections_on_leakage(detections, leakage_flags)
    f_correct.append(logical_fidelity_from_detections(corrected_dets))

# Plot
import matplotlib.pyplot as plt

p_vals = np.linspace(0.0, 0.1, 10)
f_post = []
f_correct = []

for p in p_vals:
    leakage_flags = inject_leakage_flags(num_shots=100, num_qubits=9, p_leak=p)
    detections = circuit.compile_detector_sampler().sample(100)

    # Post-selected
    clean_dets = [d for d, l in zip(detections, leakage_flags) if not np.any(l)]
    f_post.append(logical_fidelity_from_detections(clean_dets))

    # Reset/correction
    corrected_dets = randomly_flip_detections_on_leakage(detections, leakage_flags)
    f_correct.append(logical_fidelity_from_detections(corrected_dets))

# Plot
plt.plot(p_vals, f_post, 'o-', label="Post-selection")
plt.plot(p_vals, f_correct, 's--', label="Reset/Correction")
plt.xlabel("Leakage probability per qubit per shot")
plt.ylabel("Logical fidelity")
plt.title("Leakage mitigation strategies in surface code")
plt.legend()
plt.grid(True)
plt.show()

#---------------------------------------------------------------------------------------------------------------------------------------------------
#---------------------------------------------------------------------------------------------------------------------------------------------------

#-----Better correction model-----
#leaked qubits cant be used again until reset
def simulate_persistent_leakage(num_shots, num_qubits, num_rounds, p_leak, p_reset):
    """
    Simulate leakage events over multiple QEC rounds with persistence.

    Args:
        p_leak: probability a qubit leaks during a round
        p_reset: probability of successfully resetting a leaked qubit
    Returns:
        List[List[bool]]: leakage flags for each shot, per round
    """
    leakage_history = []

    for _ in range(num_shots):
        round_leaks = []
        current_leak = np.zeros(num_qubits, dtype=bool)

        for _ in range(num_rounds):
            # Attempt to reset any currently leaked qubits
            reset_mask = np.random.rand(num_qubits) < p_reset
            current_leak = np.where(current_leak, ~reset_mask, False)

            # New leaks occur with probability p_leak
            new_leaks = np.random.rand(num_qubits) < p_leak
            current_leak |= new_leaks

            round_leaks.append(current_leak.copy())

        leakage_history.append(round_leaks)

    return leakage_history  # shape: [num_shots][num_rounds][num_qubits]

#Only flip the detection events (syndrome bits) that are directly connected to leaked qubits.
from collections import defaultdict

def get_approx_qubit_to_detectors_map(num_qubits: int, num_detectors: int) -> dict[int, set[int]]:
    """
    Generate a synthetic mapping: each qubit affects 2 detectors (spread out).
    Useful as a stand-in when Stim does not expose qubit ↔ detector info directly.
    """
    from collections import defaultdict
    import random
    random.seed(42)
    mapping = defaultdict(set)

    for q in range(num_qubits):
        # Assign 2 random detectors to this qubit
        mapping[q] = set(random.sample(range(num_detectors), k=2))

    return mapping
qubit_to_detectors = get_approx_qubit_to_detectors_map(num_qubits=9, num_detectors=circuit.num_detectors)

print("Qubit-to-detector map (approx):")
for q, dets in sorted(qubit_to_detectors.items()):
    print(f"Qubit {q} → Detectors {sorted(dets)}")

def smart_flip_detections(detections, leakage_flags, qubit_to_detectors, num_detectors):
    """
    Flip only the detector bits that are connected to leaked qubits.

    Args:
        detections (ndarray): Raw detection event matrix (bool), shape (shots, detectors)
        leakage_flags (list): List of bool arrays indicating leakage per qubit
        qubit_to_detectors (dict): Map from qubit index to set of detector indices
        num_detectors (int): Total number of detectors in circuit

    Returns:
        List of corrected detection shots (bool arrays)
    """
    corrected_dets = []

    for shot, leaks in zip(detections, leakage_flags):
        corrupted_shot = shot.copy()
        corrupt_indices = set()

        for q_index, leaked in enumerate(leaks):
            if leaked:
                corrupt_indices |= qubit_to_detectors.get(q_index, set())

        # Create a mask to flip only affected detectors
        flip_mask = np.zeros(num_detectors, dtype=bool)
        flip_mask[list(corrupt_indices)] = True

        noise = np.random.randint(0, 2, size=num_detectors).astype(bool)
        corrupted_shot ^= (flip_mask & noise)

        corrected_dets.append(corrupted_shot)

    return corrected_dets

corrected_dets = smart_flip_detections(
    detections=detections,
    leakage_flags=leakage_flags,
    qubit_to_detectors=qubit_to_detectors,
    num_detectors=circuit.num_detectors
)

fidelity_smart = logical_fidelity_from_detections(corrected_dets)
print(f"Logical fidelity (smart correction): {fidelity_smart:.3f}")

#--------Plot----------
p_vals = np.linspace(0.0, 0.1, 10)
f_post, f_naive, f_smart = [], [], []

for p in p_vals:
    leakage_flags = inject_leakage_flags(num_shots=100, num_qubits=9, p_leak=p)
    detections = circuit.compile_detector_sampler().sample(100)

    clean_dets = [d for d, l in zip(detections, leakage_flags) if not np.any(l)]
    f_post.append(logical_fidelity_from_detections(clean_dets))

    naive = randomly_flip_detections_on_leakage(detections, leakage_flags)
    f_naive.append(logical_fidelity_from_detections(naive))

    smart = smart_flip_detections(detections, leakage_flags, qubit_to_detectors, circuit.num_detectors)
    f_smart.append(logical_fidelity_from_detections(smart))

# Plot all
plt.plot(p_vals, f_post, 'o-', label="Post-selection")
plt.plot(p_vals, f_naive, 's--', label="Naive Reset")
plt.plot(p_vals, f_smart, 'd-.', label="Smart Correction")
plt.xlabel("Leakage probability per qubit per shot")
plt.ylabel("Logical fidelity")
plt.title("Smart vs Naive Leakage Correction in Surface Code")
plt.legend()
plt.grid(True)
plt.show()

