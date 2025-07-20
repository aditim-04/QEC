import stim 
import pymatching
import numpy as np
import os
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.utils import shuffle
import matplotlib.pyplot as plt

def generate_multi_round_dataset(distance=3, rounds=10, shots=10000, noise=0.001):
    print(f"Generating multi-round dataset: d={distance}, rounds={rounds}, shots={shots}")

    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=noise
    )

    det_sampler = circuit.compile_detector_sampler()
    matching = pymatching.Matching.from_stim_circuit(circuit)

    detections = det_sampler.sample(shots)  # shape: [shots, total_detectors]
    total_detectors = detections.shape[1]
    detectors_per_round = total_detectors // rounds

    # Extract logical observable manually
    observable_targets = []
    for instruction in circuit:
        if instruction.name == "OBSERVABLE_INCLUDE":
            observable_targets.append([t.value for t in instruction.targets_copy()])

    assert len(observable_targets) == 1, "Expected one logical observable"
    logical_obs = np.zeros(total_detectors, dtype=np.uint8)
    for t in observable_targets[0]:
        logical_obs[t] = 1

    # Logical outcome: dot product of corrected syndrome and observable
    corrections = [matching.decode(d) for d in detections]
    y = [
        np.dot((np.array(d, dtype=np.uint8) ^ np.array(c, dtype=np.uint8)) % 2, logical_obs) % 2
        for d, c in zip(detections, corrections)
    ]
    y = np.array(y, dtype=np.uint8)

    # Reshape detections → [shots, rounds, detectors_per_round]
    X = detections.reshape((shots, rounds, detectors_per_round)).astype(np.uint8)

    return X, y


def save_multi_round_dataset(X, y, distance, rounds):
    os.makedirs("qec_multiround", exist_ok=True)
    np.save(f"qec_multiround/X_d{distance}_r{rounds}.npy", X)
    np.save(f"qec_multiround/y_d{distance}_r{rounds}.npy", y)
    print(f"✅ Saved: X shape {X.shape}, y shape {y.shape}")

if __name__ == "__main__":
    distance = 3
    rounds = 10
    shots = 10000

    X, y = generate_multi_round_dataset(distance=distance, rounds=rounds, shots=shots)
    X, y = shuffle(X, y, random_state=42)
    save_multi_round_dataset(X, y, distance, rounds)



# Load Data
distance = 3
rounds = 10

X = np.load(f"qec_multiround/X_d{distance}_r{rounds}.npy")
y = np.load(f"qec_multiround/y_d{distance}_r{rounds}.npy")

print(f"X shape: {X.shape}, y shape: {y.shape}")


# Flatten input for MLP / RF
shots, r, d = X.shape
X_flat = X.reshape((shots, r * d))
X_flat, y = shuffle(X_flat, y, random_state=42)


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_flat, y, test_size=0.2, random_state=42
)


# Train model (start with MLP)
model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)
# Alternative: RandomForestClassifier(n_estimators=100)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)


# Evaluate
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy: {acc:.4f}")
print(classification_report(y_test, y_pred, digits=3))

# Optional: Plot distribution
plt.hist(y, bins=2)
plt.xticks([0, 1])
plt.title("Logical Error Label Distribution")
plt.xlabel("Logical Error")
plt.ylabel("Count")
plt.show()

#-----------------------------------------------------------------------------------------------------------------------------------------
# Multiple rounds case
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Dense, Flatten, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

# -------------------------------
# Load Data
# -------------------------------
distance = 3
rounds = 10

X = np.load(f"qec_multiround/X_d{distance}_r{rounds}.npy")  # shape: [shots, rounds, detectors]
y = np.load(f"qec_multiround/y_d{distance}_r{rounds}.npy")  # shape: [shots]

X, y = shuffle(X, y, random_state=42)

# -------------------------------
# Split Data
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Build 1D CNN Model
# -------------------------------
model = Sequential([
    Input(shape=X_train.shape[1:]),  # (rounds, detectors)
    Conv1D(64, kernel_size=3, activation='relu', padding='same'),
    MaxPooling1D(pool_size=2),
    Dropout(0.2),
    Conv1D(128, kernel_size=3, activation='relu', padding='same'),
    MaxPooling1D(pool_size=2),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -------------------------------
# Train
# -------------------------------
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=20,
    batch_size=128,
    callbacks=[early_stop],
    verbose=1
)

# -------------------------------
# Evaluate
# -------------------------------
y_pred = (model.predict(X_test) > 0.5).astype("int32").flatten()
acc = accuracy_score(y_test, y_pred)

print(f"\n✅ CNN Accuracy: {acc:.4f}")
print(classification_report(y_test, y_pred, digits=3))

#------------------------------------------------------------------------------------------------------------------------------------
# Early error detection
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, Input
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# -------------------------------
# Config
# -------------------------------
distance = 3
total_rounds = 10
detectors = 8
rounds_to_try = [2, 4, 6, 8, 10]
results = []

# Load dataset
X = np.load(f"qec_multiround/X_d{distance}_r{total_rounds}.npy")  # shape: [shots, 10, 8]
y = np.load(f"qec_multiround/y_d{distance}_r{total_rounds}.npy")

# Shuffle once
rng = np.random.default_rng(42)
idx = rng.permutation(len(X))
X = X[idx]
y = y[idx]

# -------------------------------
# Loop over round truncations
# -------------------------------
for r in rounds_to_try:
    print(f"\n🌀 Using first {r} rounds")

    X_trunc = X[:, :r, :]  # truncate time axis
    X_train, X_test, y_train, y_test = train_test_split(
        X_trunc, y, test_size=0.2, random_state=42
    )

    # CNN model
    model = Sequential([
        Input(shape=(r, detectors)),
        Conv1D(64, kernel_size=3, activation='relu', padding='same'),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=10,
        batch_size=128,
        verbose=0
    )

    # Evaluate
    y_pred = (model.predict(X_test) > 0.5).astype("int32").flatten()
    acc = accuracy_score(y_test, y_pred)
    results.append((r, acc))

    print(f"✅ Accuracy (first {r} rounds): {acc:.4f}")
    print(classification_report(y_test, y_pred, digits=3))

# -------------------------------
# Plot results
# -------------------------------
round_counts, accuracies = zip(*results)
plt.plot(round_counts, accuracies, 'o-', color='blue', linewidth=2)
plt.xlabel("Number of Rounds Used")
plt.ylabel("CNN Accuracy")
plt.title("Early Logical Error Detection Accuracy vs Syndrome History")
plt.grid(True)
plt.tight_layout()
plt.show()

