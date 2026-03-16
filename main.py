import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

# --- STANDALONE UTILITIES ---
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def mse_loss(y_pred, y_true):
    return np.mean((y_pred - y_true) ** 2)

def bce_loss(y_pred, y_true):
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

# --- LINEAR REGRESSION CLASS ---
class LinearRegressionGD:
    def __init__(self, lr=0.01, n_iter=1000):
        self.lr, self.n_iter = lr, n_iter
        self.weights, self.bias, self.loss_history = None, None, []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights, self.bias = np.zeros(n_features), 0.0
        for _ in range(self.n_iter):
            y_pred = X @ self.weights + self.bias
            self.loss_history.append(mse_loss(y_pred, y))
            error = y_pred - y
            self.weights -= self.lr * (2 / n_samples) * (X.T @ error)
            self.bias -= self.lr * (2 / n_samples) * np.sum(error)
        return self

# --- LOGISTIC REGRESSION CLASS ---
class LogisticRegressionGD:
    def __init__(self, lr=0.1, n_iter=1000):
        self.lr, self.n_iter = lr, n_iter
        self.weights, self.bias, self.loss_history = None, None, []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights, self.bias = np.zeros(n_features), 0.0
        for _ in range(self.n_iter):
            y_pred = sigmoid(X @ self.weights + self.bias)
            self.loss_history.append(bce_loss(y_pred, y))
            error = y_pred - y
            self.weights -= self.lr * (1 / n_samples) * (X.T @ error)
            self.bias -= self.lr * (1 / n_samples) * np.sum(error)
        return self

# --- THE MAIN PROJECT FLOW ---
def main():
    print("=" * 60)
    print(" Day 4 Practice Project: Single Flow Version")
    print("=" * 60)
    
    output_path = Path("output")
    output_path.mkdir(exist_ok=True)

    # 1. Linear Regression Demo
    print("\nPART 1: Running Linear Regression...")
    X_lin = np.random.rand(100, 1) * 10
    y_lin = 2.5 * X_lin + 5 + np.random.randn(100, 1)
    lin_model = LinearRegressionGD().fit(X_lin, y_lin.flatten())
    
    # 2. Logistic Regression Demo
    print("PART 2: Running Logistic Regression...")
    X_log = np.random.randn(200, 2) + np.array([[2, 2]])
    X_log_neg = np.random.randn(200, 2) + np.array([[-2, -2]])
    X_all = np.vstack([X_log, X_log_neg])
    y_all = np.hstack([np.ones(200), np.zeros(200)])
    log_model = LogisticRegressionGD().fit(X_all, y_all)

    # 3. Visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(X_lin, y_lin)
    axes[0].plot(X_lin, X_lin * lin_model.weights + lin_model.bias, color='red')
    axes[0].set_title("Linear Fit")
    
    axes[1].scatter(X_all[:, 0], X_all[:, 1], c=y_all, cmap='bwr', alpha=0.5)
    axes[1].set_title("Logistic Boundary")
    
    plt.savefig(output_path / "combined_results.png")
    print("\n✅ Project Complete! Graphs saved to output/combined_results.png")
    plt.show()

if __name__ == "__main__":
    main()