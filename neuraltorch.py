import numpy as np
import torch
import torch.nn as nn

N_SAMPLES = 999
LEARNING_RATE = 0.025
SEED = 100
EPOCHS = 500
HIDDEN = 8
NEW_POINT = [0.5, 0.25]

torch.manual_seed(SEED)
device = torch.device("cpu")


def make_moons(n_samples, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    n = n_samples // 2
    t = rng.uniform(0, np.pi, n)
    upper = np.c_[np.cos(t), np.sin(t)]
    lower = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.vstack([upper, lower]) + rng.normal(0, noise, (2 * n, 2))
    y = np.r_[np.zeros(n), np.ones(n)].reshape(-1, 1)
    return X.astype(np.float32), y.astype(np.float32)


X, y = make_moons(N_SAMPLES)
print(f"Số mẫu thực tế: {len(X)}")
idx = np.random.default_rng(1).permutation(len(X))
split = int(0.8 * len(X))
X_train = torch.from_numpy(X[idx[:split]]).to(device)
y_train = torch.from_numpy(y[idx[:split]]).to(device)
X_test = torch.from_numpy(X[idx[split:]]).to(device)
y_test = torch.from_numpy(y[idx[split:]]).to(device)

model = nn.Sequential(
    nn.Linear(2, HIDDEN),
    nn.Tanh(),
    nn.Linear(HIDDEN, 1),
).to(device)

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


def accuracy(X_, y_):
    with torch.no_grad():
        pred = (torch.sigmoid(model(X_)) >= 0.5).float()
        return (pred == y_).float().mean().item()


for epoch in range(1, EPOCHS + 1):
    optimizer.zero_grad()
    loss = loss_fn(model(X_train), y_train)
    loss.backward()
    optimizer.step()
    if epoch % 50 == 0:
        print(f"Epoch {epoch:4d} | loss = {loss.item():.4f}")

print(f"\nĐộ chính xác train: {accuracy(X_train, y_train) * 100:.1f}%")
print(f"Độ chính xác test : {accuracy(X_test, y_test) * 100:.1f}%")

new_point = torch.tensor([NEW_POINT], dtype=torch.float32)
with torch.no_grad():
    p = torch.sigmoid(model(new_point)).item()
print(f"\nĐiểm mới {NEW_POINT} -> xác suất lớp 1 = {p:.3f} -> lớp {int(p >= 0.5)}")