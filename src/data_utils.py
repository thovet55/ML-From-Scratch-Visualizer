import numpy as np


def train_test_split(X, y, test_ratio=0.3, seed=42):
    """
    Split dataset into training set and test set.

    Parameters
    ----------
    X : np.ndarray
        Features.
    y : np.ndarray
        Labels.
    test_ratio : float
        Ratio of test data.
    seed : int
        Random seed for reproducibility.
    """
    X = np.array(X)
    y = np.array(y)

    if len(X) != len(y):
        raise ValueError("X and y must have the same number of samples.")

    np.random.seed(seed)

    indices = np.arange(len(X))
    np.random.shuffle(indices)

    test_size = int(len(X) * test_ratio)

    test_indices = indices[:test_size]
    train_indices = indices[test_size:]

    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test