import numpy as np
import matplotlib.pyplot as plt
import os

# --- UTILS (Integrated so the script runs standalone) ---
def mse_loss(y_pred, y_true):
    return np.mean((y_pred - y_true) ** 2)

def normalize(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    return (X - mean) / std, mean, std

# --- CORE CLASS ---
class LinearRegressionGD:
    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionGD":
        n_samples, n_features = X.shape
        # Initialize
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for iteration in range(self.n_iterations):
            # 1. Prediction (Forward Pass)
            y_pred = X @ self.weights + self.bias
            
            # 2. Compute Loss
            loss = mse_loss(y_pred, y)
            self.loss_history.append(loss)

            # 3. Calculate Gradients (Backward Pass)
            error = y_pred - y
            dL_dw = (2 / n_samples) * (X.T @ error)
            dL_db = (2 / n_samples) * np.sum(error)

            # 4. Update Parameters
            self.weights -= self.lr * dL_dw
            self.bias -= self.lr * dL_db

            if (iteration + 1) % 200 == 0:
                print(f" Iteration {iteration+1:4d}/{self.n_iterations} | Loss: {loss:.6f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.weights + self.bias

# --- DEMO EXECUTION ---
def run_linear_regression_demo(save_dir: str = "output"):
    os.makedirs(save_dir, exist_ok=True)
    print("=" * 55)
    print(" Linear Regression via Gradient Descent")
    print("=" * 55)

    # 1. Generate Synthetic Data
    np.random.seed(42)
    n = 200
    X_raw = np.random.uniform(20, 120, size=(n, 1)) # Size in m2
    # price = 3.5 * size + 10 + noise
    y = 3.5 * X_raw.flatten() + 10.0 + np.random.randn(n) * 15 

    # 2. Preprocess
    X_norm, x_mean, x_std = normalize(X_raw)
    split = int(0.8 * n)
    X_train, X_test = X_norm[:split], X_norm[split:]
    y_train, y_test = y[:split], y[split:]

    # 3. Train
    model = LinearRegressionGD(learning_rate=0.05, n_iterations=1000)
    model.fit(X_train, y_train)

    # 4. Evaluate
    y_pred_test = model.predict(X_test)
    test_mse = mse_loss(y_pred_test, y_test)
    r2 = 1 - (np.sum((y_test - y_pred_test)**2) / np.sum((y_test - np.mean(y_test))**2))

    print(f"\nFinal Results -> RMSE: {np.sqrt(test_mse):.4f} | R2: {r2:.4f}")

    # 5. Plotting
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Loss Plot
    axes[0].plot(model.loss_history)
    axes[0].set_title("Loss Curve (Log Scale)")
    axes[0].set_yscale('log')
    
    # Prediction Plot
    axes[1].scatter(X_norm, y, alpha=0.3)
    X_line = np.linspace(X_norm.min(), X_norm.max(), 100).reshape(-1, 1)
    axes[1].plot(X_line, model.predict(X_line), color='red', linewidth=3)
    axes[1].set_title("Fitted Regression Line")

    # Residual Plot
    axes[2].scatter(y_pred_test, y_test - y_pred_test, color='purple')
    axes[2].axhline(0, color='black', linestyle='--')
    axes[2].set_title("Residuals (Error Distribution)")

    plt.tight_layout()
    plt.savefig(f"{save_dir}/linear_regression.png")
    plt.show()

if __name__ == "__main__":
    run_linear_regression_demo()