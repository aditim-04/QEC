#ml assisted decoding
import stim
import pymatching
import numpy as np
import os
from sklearn.utils import shuffle

# -------------------------------
# Generate labeled QEC data
# -------------------------------
def generate_dataset(distance, shots=100000, rounds=5, noise=0.001):
    print(f"Generating data for d={distance}")
    
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=noise
    )

    sampler = circuit.compile_detector_sampler()
    matching = pymatching.Matching.from_stim_circuit(circuit)

    detections = sampler.sample(shots=shots)
    corrections = [matching.decode(d) for d in detections]

    # Extract observable from circuit manually
    observable_targets = []
    for instruction in circuit:
        if instruction.name == "OBSERVABLE_INCLUDE":
            observable_targets.append([t.value for t in instruction.targets_copy()])

    assert len(observable_targets) == 1, "Expected only one logical observable"
    logical_obs = np.zeros_like(detections[0], dtype=np.uint8)
    for t in observable_targets[0]:
        logical_obs[t] = 1

    X, y = [], []
    for dets, corr in zip(detections, corrections):
        full = (np.array(dets, dtype=np.uint8) ^ np.array(corr, dtype=np.uint8)) % 2
        obs_flip = np.dot(full, logical_obs) % 2
        y.append(obs_flip)
        X.append(dets)

    return np.array(X, dtype=np.uint8), np.array(y, dtype=np.uint8)



# -------------------------------
# Save as .npy files
# -------------------------------
def save_dataset(X, y, distance):
    os.makedirs("qec_data", exist_ok=True)
    np.save(f"qec_data/X_d{distance}.npy", X)
    np.save(f"qec_data/y_d{distance}.npy", y)
    print(f"Saved d={distance}: X shape {X.shape}, y shape {y.shape}")

# -------------------------------
# Generate all datasets
# -------------------------------
def generate_and_save_all():
    distances = [3, 5, 7, 9, 11, 13]
    for d in distances:
        X, y = generate_dataset(distance=d, shots=100000)
        X, y = shuffle(X, y, random_state=42)
        save_dataset(X, y, d)

# -------------------------------
# Train + evaluate classifiers
# -------------------------------
def train_and_evaluate_all():
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, accuracy_score

    distances = [3, 5, 7, 9, 11, 13]
    accuracies = []

    for d in distances:
        print(f"\nTraining on distance d={d}")
        X = np.load(f"qec_data/X_d{d}.npy")
        y = np.load(f"qec_data/y_d{d}.npy")

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        accuracies.append(acc)

        print(f"Accuracy for d={d}: {acc:.3f}")
        print(classification_report(y_test, y_pred, digits=3))

    # Plot accuracy vs distance
    plt.figure(figsize=(8, 5))
    plt.plot(distances, accuracies, 'o-', linewidth=2, color='blue')
    plt.xlabel("Code Distance (d)")
    plt.ylabel("Classification Accuracy")
    plt.title("ML Logical Error Detection Accuracy vs Code Distance")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    generate_and_save_all()
    train_and_evaluate_all()
