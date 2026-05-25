import numpy as np
from collections import Counter


class KNNClassifier:
    """
    A simple K-Nearest Neighbors classifier implemented from scratch.

    Parameters
    ----------
    k : int
        Number of nearest neighbors used for voting.
    """

    def __init__(self, k=3):
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """
        Store the training data.

        Parameters
        ----------
        X : np.ndarray
            Training features with shape (n_samples, n_features).
        y : np.ndarray
            Training labels with shape (n_samples,).
        """
        X = np.array(X)
        y = np.array(y)

        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples.")

        if self.k > len(X):
            raise ValueError("k cannot be larger than the number of training samples.")

        self.X_train = X
        self.y_train = y

    def _euclidean_distance(self, x1, x2):
        """
        Compute Euclidean distance between two vectors.
        """
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def predict_one(self, x):
        """
        Predict the label of a single sample.
        """
        if self.X_train is None or self.y_train is None:
            raise ValueError("Model has not been fitted yet.")

        distances = []

        for i, train_sample in enumerate(self.X_train):
            dist = self._euclidean_distance(x, train_sample)
            distances.append((dist, self.y_train[i]))

        distances.sort(key=lambda item: item[0])

        k_nearest_labels = [label for _, label in distances[:self.k]]

        most_common = Counter(k_nearest_labels).most_common(1)

        return most_common[0][0]

    def predict(self, X):
        """
        Predict labels for multiple samples.
        """
        X = np.array(X)
        predictions = []

        for x in X:
            pred = self.predict_one(x)
            predictions.append(pred)

        return np.array(predictions)