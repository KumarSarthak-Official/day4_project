import numpy as np
import matplotlib.pyplot as plt
import os

# --- STANDALONE UTILS ---
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def binary_cross_entropy(y_pred, y_true):
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def accuracy(y_pred_proba, y_true):
    y_pred = (y_pred_proba >= 0.5).astype(int)
    return np.mean(y_pred == y_true)

def normalize(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0) + 1e-10
    return (X - mean) / std, mean, std

# --- LOGISTIC REGRESSION CLASS ---
class LogisticRegressionGD:
    def __init__(self, learning_rate=0.1, n_iterations=1000):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []
        self.acc_history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        
        for i in range(self.n_iterations):
            z = X @ self.weights + self.bias
            y_pred = sigmoid(z)
            
            self.loss_history.append(binary_cross_entropy(y_pred, y))
            self.acc_history.append(accuracy(y_pred, y))

            # Gradient Descent
            error = y_pred - y
            self.weights -= self.lr * (1 / n_samples) * (X.T @ error)
            self.bias -= self.lr * (1 / n_samples) * np.sum(error)
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.weights + self.bias)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

# --- EXECUTION FLOW ---
def run_demo():
    save_dir = "output"
    os.makedirs(save_dir, exist_ok=True)
    
    # Generate Synthetic Data (Simplifies the demo)
    np.random.seed(42)
    n = 1000
    # Class 0: Short reviews, Class 1: Long reviews
    X_neg = np.random.randn(n//2, 2) + [1, 1]
    X_pos = np.random.randn(n//2, 2) + [3, 3]
    X = np.vstack([X_pos, X_neg])
    y = np.hstack([np.ones(n//2), np.zeros(n//2)])
    
    X_norm, _, _ = normalize(X)
    
    model = LogisticRegressionGD(learning_rate=0.1, n_iterations=1000)
    model.fit(X_norm, y)
    
    # Plotting
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Decision Boundary
    h = .02
    x_min, x_max = X_norm[:, 0].min() - .5, X_norm[:, 0].max() + .5
    y_min, y_max = X_norm[:, 1].min() - .5, X_norm[:, 1].max() + .5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, cmap=plt.cm.RdYlGn, alpha=0.3)
    axes[0].scatter(X_norm[:, 0], X_norm[:, 1], c=y, edgecolors='k', cmap=plt.cm.RdYlGn)
    axes[0].set_title("Decision Boundary")
    
    # Loss/Acc Curve
    axes[1].plot(model.loss_history, label="Loss", color="red")
    axes[1].set_title("Training Progress")
    axes[1].legend()
    
    plt.savefig(f"{save_dir}/logistic_results.png")
    plt.show()

if __name__ == "__main__":
    run_demo()