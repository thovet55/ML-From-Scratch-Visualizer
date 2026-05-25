import numpy as np


def accuracy_score(y_true, y_pred):
    """
    Compute classification accuracy.

    Accuracy = number of correct predictions / total number of samples
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    correct = np.sum(y_true == y_pred)
    total = len(y_true)

    return correct / total