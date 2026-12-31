import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import tensorflow as tf

tf.random.set_seed(100)
np.random.seed(100)

def make_moons(n_samples=999, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    n = n_samples // 2
    t = rng.uniform(0, np.pi, n)
    upper = np.c_[np.cos(t), np.sin(t)]
    lower = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.vstack([upper, lower]) + rng.normal(0, noise, (2 * n, 2))
    y = np.r_[np.zeros(n), np.ones(n)]
    return X.astype("float32"), y.astype("float32")


X, y = make_moons()
idx = np.random.default_rng(1).permutation(len(X))
split = int(0.8 * len(X))
X_train, y_train = X[idx[:split]], y[idx[:split]]
X_test, y_test = X[idx[split:]], y[idx[split:]]

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(2,)),
    tf.keras.layers.Dense(8, activation="tanh"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.025),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
model.summary()

model.fit(X_train, y_train, epochs=999, batch_size=len(X_train), verbose=0)

_, acc_train = model.evaluate(X_train, y_train, verbose=0)
_, acc_test = model.evaluate(X_test, y_test, verbose=0)
print(f"\nĐộ chính xác train: {acc_train * 100:.1f}%")
print(f"Độ chính xác test : {acc_test * 100:.1f}%")

p = float(model.predict(np.array([[0.5, 0.25]], dtype="float32"), verbose=0)[0, 0])
print(f"\nĐiểm mới [0.5, 0.25] -> xác suất lớp 1 = {p:.3f} -> lớp {int(p >= 0.5)}")