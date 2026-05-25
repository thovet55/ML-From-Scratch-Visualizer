import numpy as np
import matplotlib.pyplot as plt
from src.knn import KNNClassifier
from src.metrics import accuracy_score
from src.data_utils import train_test_split


def main():
    # A tiny 2D toy dataset.
    # Each sample has two features: [x1, x2].
    X = np.array([
        [1.0, 2.0],
        [1.5, 1.8],
        [2.0, 2.2],
        [5.0, 8.0],
        [6.0, 8.5],
        [7.0, 9.0],
        [1.0, 0.6],
        [1.2, 1.0],
        [6.5, 7.5],
        [7.5, 8.0],
    ])

    # Labels:
    # 0 means class A.
    # 1 means class B.
    y = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 1])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_ratio=0.3, seed=42
    )

    model = KNNClassifier(k=3)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    print("X_test:")
    print(X_test)

    print("\ny_true:")
    print(y_test)

    print("\ny_pred:")
    print(y_pred)

    print(f"\nAccuracy: {acc:.2f}")
    plt.figure(figsize=(6, 5))

    plt.scatter(
        X_train[:, 0],
        X_train[:, 1],
        c=y_train,
        marker="o",
        label="Train"
    )

    plt.scatter(
        X_test[:, 0],
        X_test[:, 1],
        c=y_pred,
        marker="x",
        label="Test Prediction"
    )

    plt.title("KNN Classification Result")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()