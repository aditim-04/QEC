import stim
import pymatching
import numpy as np
import os
import matplotlib.pyplot as plt
from keras.models import Model
from keras.layers import Dense, Input, Dropout, Reshape, Conv1D, BatchNormalization, GlobalMaxPooling1D
from keras.callbacks import EarlyStopping
from keras.regularizers import l2

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def generate_dual_logical_dataset(distance, rounds, shots, noise):
    print(f"Generating dual data for d={distance}, rounds={rounds}, shots={shots}, noise={noise}")
    # Z error detection
    circuit_z = stim.Circuit.generated("surface_code:rotated_memory_z", distance=distance, rounds=rounds,
                                       after_clifford_depolarization=noise)
    sampler_z = circuit_z.compile_detector_sampler()
    syndromes_z = sampler_z.sample(shots, bit_packed=False).astype(np.uint8)
    dem_z = circuit_z.detector_error_model(decompose_errors=True)
    matching_z = pymatching.Matching.from_detector_error_model(dem_z)
    logical_z = matching_z.decode_batch(syndromes_z).astype(np.uint8)

    # X error detection
    circuit_x = stim.Circuit.generated("surface_code:rotated_memory_x", distance=distance, rounds=rounds,
                                       after_clifford_depolarization=noise)
    sampler_x = circuit_x.compile_detector_sampler()
    syndromes_x = sampler_x.sample(shots, bit_packed=False).astype(np.uint8)
    dem_x = circuit_x.detector_error_model(decompose_errors=True)
    matching_x = pymatching.Matching.from_detector_error_model(dem_x)
    logical_x = matching_x.decode_batch(syndromes_x).astype(np.uint8)

    max_len = max(syndromes_x.shape[1], syndromes_z.shape[1])
    syndromes_x = np.pad(syndromes_x, ((0, 0), (0, max_len - syndromes_x.shape[1])), 'constant')
    syndromes_z = np.pad(syndromes_z, ((0, 0), (0, max_len - syndromes_z.shape[1])), 'constant')

    X = np.concatenate([syndromes_x, syndromes_z], axis=1)
    y = np.stack([logical_x, logical_z], axis=1)
    return X, y, X.shape[1]

def pad_input(X, target_len):
    if X.shape[1] > target_len:
        return None
    return np.pad(X, ((0, 0), (0, target_len - X.shape[1])), 'constant')

def build_cnn_decoder_model(input_dim):
    inputs = Input(shape=(input_dim,))
    x = Reshape((input_dim, 1))(inputs)

    x = Conv1D(filters=64, kernel_size=5, padding='same', activation='relu', kernel_regularizer=l2(1e-4))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    x = Conv1D(filters=64, kernel_size=3, padding='same', activation='relu', kernel_regularizer=l2(1e-4))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    x = GlobalMaxPooling1D()(x)
    x = Dense(128, activation='relu', kernel_regularizer=l2(1e-4))(x)
    x = Dropout(0.4)(x)
    outputs = Dense(2, activation='sigmoid')(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def train_dual_decoder(train_distances, test_distances, rounds=5, shots_train=30000, shots_test=5000, noise=0.01):
    all_X, all_y = [], []
    max_len = 0

    for d in train_distances:
        X, y, n = generate_dual_logical_dataset(d, rounds, shots_train, noise)
        all_X.append(X)
        all_y.append(y)
        max_len = max(max_len, n)

    X_train = np.vstack([pad_input(X, max_len) for X in all_X])
    y_train = np.vstack(all_y)
    idx = np.random.permutation(len(X_train))
    X_train, y_train = X_train[idx], y_train[idx]

    model = build_cnn_decoder_model(input_dim=max_len)
    early_stop = EarlyStopping(patience=8, restore_best_weights=True, monitor='val_loss')

    model.fit(X_train, y_train, batch_size=256, epochs=50, validation_split=0.2, callbacks=[early_stop], verbose=1)

    ml_x_fail, ml_z_fail, mwpm_x_fail, mwpm_z_fail, dvals = [], [], [], [], []

    for d in test_distances:
        X_test, y_test, n_test = generate_dual_logical_dataset(d, rounds, shots_test, noise)
        padded = pad_input(X_test, max_len)
        if padded is None:
            print(f"⚠️ Skipping d={d}: input length {n_test} > model input size {max_len}")
            continue
        y_pred = (model.predict(padded) > 0.5).astype(np.uint8)

        fx = np.mean(y_pred[:, 0] != y_test[:, 0])
        fz = np.mean(y_pred[:, 1] != y_test[:, 1])
        ml_x_fail.append(fx)
        ml_z_fail.append(fz)
        mwpm_x_fail.append(np.mean(y_test[:, 0]))
        mwpm_z_fail.append(np.mean(y_test[:, 1]))
        dvals.append(d)

        print(f"\n🎯 d={d}")
        print(f"  Logical X failure: ML={fx:.4f}, MWPM={mwpm_x_fail[-1]:.4f}")
        print(f"  Logical Z failure: ML={fz:.4f}, MWPM={mwpm_z_fail[-1]:.4f}")

    if dvals:
        plt.figure(figsize=(8, 6))
        plt.plot(dvals, mwpm_z_fail, 'o--', label='MWPM Z')
        plt.plot(dvals, ml_z_fail, 'o-', label='ML Z')
        plt.plot(dvals, mwpm_x_fail, 's--', label='MWPM X')
        plt.plot(dvals, ml_x_fail, 's-', label='ML X')
        plt.yscale('log')
        plt.xlabel('Code Distance (d)')
        plt.ylabel('Logical Failure Rate')
        plt.title('Logical Failure Rate vs Code Distance')
        plt.grid(True, which='both', linestyle='--')
        plt.legend()
        plt.tight_layout()
        plt.show()
    else:
        print("❌ No valid test distances to evaluate or plot.")

    return model

if __name__ == "__main__":
    model = train_dual_decoder(
        train_distances=[3, 5],
        test_distances=[3, 5, 7, 9, 11],
        rounds=5,
        shots_train=30000,
        shots_test=5000,
        noise=0.01
    )
