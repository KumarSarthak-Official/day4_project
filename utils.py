import numpy as np

def sigmoid(z:np.ndarray)->np.ndarray:
    """
    Sigmoid activation:σ(z) = 1 / (1 + e^(-z))
    Maps any real number to (0, 1).
    Used in logistic regression and neural network output layers.
    Numerically stable version: handles very large and very small z."""

    #clip to prevent overflow in exp
    z=np.clip(z,-500,500)
    return 1.0/(1.0 +np.exp(-z))

def sigmoid_derivative(z:np.ndarray)->np.ndarray:
    """Derivative of sigmoid:σ(z) * (1 - σ(z))
    Used in backpropagation."""

    s=sigmoid(z)
    return s*(1-s)

def mse_loss(y_pred:np.ndarray,y_true:np.ndarray)->float:
    """Mean Squared Error Loss
    MSE = (1/n) Σ (y_pred - y_true)²
    Used for regression problems."""

    return float(np.mean((y_pred-y_true)**2))

def binary_cross_entropy(y_pred:np.ndarray,y_true:np.ndarray)->float:
    """Binary Cross-Entropy loss.
    BCE = -(1/n) Σ [y*log(p) + (1-y)*log(1-p)]
    Used for binary classification.
    Clip predictions to avoid log(0) which is undefined.
    """
    y_pred=np.clip(y_pred,1e-7,1-1e-7)
    return float(-np.mean(y_true*np.log(y_pred)+(1-y_true)*np.log(1-y_pred)))

def accuracy(y_pred_proba:np.ndarray,y_true:np.ndarray,threshold:float=0.5)->float:
    """Classification accuracy.
    Converts probabilities to binary predictions using threshold."""

    y_pred_binary=(y_pred_proba>=threshold).astype(int)
    return float(np.mean(y_pred_binary==y_true))

def normalize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Standardize features: subtract mean, divide by std.
    Returns (normalized_X, mean, std) so you can apply same transform to test set.
    """
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1.0 # avoid division by zero for constant features
    return (X - mean) / std, mean, std
# Quick tests
if __name__ == "__main__":
    z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    print("Sigmoid test:")
    print(f" sigmoid({z}) = {sigmoid(z).round(4)}")
    print(f" sigmoid(0) = 0.5? {np.isclose(sigmoid(np.array([0.0]))[0], 0.5)}")
    y_pred = np.array([0.9, 0.1, 0.8, 0.3])
    y_true = np.array([1, 0, 1, 0])
    print(f"\nBCE (good predictions): {binary_cross_entropy(y_pred, y_true):.4f}")
    print(f"Accuracy: {accuracy(y_pred, y_true)*100:.1f}%")