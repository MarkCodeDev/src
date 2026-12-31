import numpy as np
from sklearn.datasets import fetch_openml

print("Đang tải bộ dữ liệu MNIST...")
mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
X_all, y_all = mnist["data"] / 255.0, mnist["target"].astype(int)

X_train, y_train = X_all[:60000].T, y_all[:60000]  # X_train: (784, 60000)
X_test, y_test = X_all[60000:].T, y_all[60000:]    # X_test:  (784, 10000)

def one_hot(y, num_classes=10):
    m = y.shape[0]
    oh = np.zeros((num_classes, m))
    oh[y, np.arange(m)] = 1
    return oh

Y_train = one_hot(y_train)

np.random.seed(42)
W1 = np.random.randn(128, 784) * np.sqrt(2. / 784) 
b1 = np.zeros((128, 1))
W2 = np.random.randn(10, 128) * np.sqrt(2. / 128)
b2 = np.zeros((10, 1))

def relu(z): return np.maximum(0, z)
def relu_deriv(z): return (z > 0).astype(float)
def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=0, keepdims=True))
    return exp_z / np.sum(exp_z, axis=0, keepdims=True)

lr = 0.15
epochs = 5
batch_size = 64
m_total = X_train.shape[1]

for epoch in range(epochs):
    perm = np.random.permutation(m_total)
    X_shuffled = X_train[:, perm]
    Y_shuffled = Y_train[:, perm]
    
    for i in range(0, m_total, batch_size):
        X_batch = X_shuffled[:, i:i+batch_size]
        Y_batch = Y_shuffled[:, i:i+batch_size]
        m = X_batch.shape[1]
        
        z1 = np.dot(W1, X_batch) + b1
        a1 = relu(z1)
        z2 = np.dot(W2, a1) + b2
        a2 = softmax(z2)
        
        cache = (z1, a1, a2)
        
        z1, a1, a2 = cache
        
        dz2 = a2 - Y_batch
        dW2 = (1 / m) * np.dot(dz2, a1.T)
        db2 = (1 / m) * np.sum(dz2, axis=1, keepdims=True)
        
        da1 = np.dot(W2.T, dz2)
        dz1 = da1 * relu_deriv(z1)
        dW1 = (1 / m) * np.dot(dz1, X_batch.T)
        db1 = (1 / m) * np.sum(dz1, axis=1, keepdims=True)
        
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2
        
    z1_test = np.dot(W1, X_test) + b1
    a1_test = relu(z1_test)
    a2_test = softmax(np.dot(W2, a1_test) + b2)
    predictions = np.argmax(a2_test, axis=0)
    accuracy = np.mean(predictions == y_test) * 100

    print(f"Epoch {epoch + 1}/{epochs} | Độ chính xác trên tập Test: {accuracy:.2f}%")