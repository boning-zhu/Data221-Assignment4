# Assignment 4
# Introduction to Data Science
# Name: Your Name

# =========================
# Imports
# =========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten
from tensorflow.keras.datasets import fashion_mnist


# Q1 - Dataset Exploration

data = load_breast_cancer()
X = data.data
y = data.target

print("Q1")
print("Shape of X:", X.shape)
print("Shape of y:", y.shape)

unique, counts = np.unique(y, return_counts=True)
print("Class counts:")
for label, count in zip(unique, counts):
    print(f"Class {label}: {count}")

# Comment:
# The dataset is slightly imbalanced, but not severely imbalanced.
# Class balance is important because if one class dominates,
# a model may achieve high accuracy by predicting the majority class too often.
# This can hide poor performance on the minority class.
print("-" * 50)


# Q2 - Decision Tree Using Entropy
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

dt_entropy = DecisionTreeClassifier(criterion="entropy", random_state=42)
dt_entropy.fit(X_train, y_train)

y_train_pred_dt = dt_entropy.predict(X_train)
y_test_pred_dt = dt_entropy.predict(X_test)

train_acc_dt = accuracy_score(y_train, y_train_pred_dt)
test_acc_dt = accuracy_score(y_test, y_test_pred_dt)

print("Q2")
print("Decision Tree (Entropy) Training Accuracy:", train_acc_dt)
print("Decision Tree (Entropy) Test Accuracy:", test_acc_dt)

# Comment:
# Entropy measures the impurity or uncertainty in a node.
# A split with high information gain reduces entropy the most.
# If training accuracy is much higher than test accuracy,
# that suggests overfitting. If they are reasonably close,
# the model generalizes better.
print("-" * 50)


# Q3 - Controlled Decision Tree
dt_constrained = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=4,
    random_state=42
)
dt_constrained.fit(X_train, y_train)

y_train_pred_constrained = dt_constrained.predict(X_train)
y_test_pred_constrained = dt_constrained.predict(X_test)

train_acc_constrained = accuracy_score(y_train, y_train_pred_constrained)
test_acc_constrained = accuracy_score(y_test, y_test_pred_constrained)

print("Q3")
print("Constrained Decision Tree Training Accuracy:", train_acc_constrained)
print("Constrained Decision Tree Test Accuracy:", test_acc_constrained)

feature_importances = dt_constrained.feature_importances_
feature_names = data.feature_names

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": feature_importances
}).sort_values(by="Importance", ascending=False)

print("Top 5 Most Important Features:")
print(importance_df.head(5))

# Comment:
# Controlling model complexity can reduce overfitting by preventing
# the tree from memorizing the training data.
# Feature importance helps interpretability because it shows which features
# influenced the model's decisions the most.
print("-" * 50)


# Q4 - Neural Network for Binary Classification
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

nn_model = Sequential([
    Dense(16, activation="relu", input_shape=(X_train_scaled.shape[1],)),
    Dense(8, activation="relu"),
    Dense(1, activation="sigmoid")
])

nn_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history = nn_model.fit(
    X_train_scaled, y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

train_loss_nn, train_acc_nn = nn_model.evaluate(X_train_scaled, y_train, verbose=0)
test_loss_nn, test_acc_nn = nn_model.evaluate(X_test_scaled, y_test, verbose=0)

print("Q4")
print("Neural Network Training Accuracy:", train_acc_nn)
print("Neural Network Test Accuracy:", test_acc_nn)

# Comment:
# Feature scaling is necessary for neural networks because large differences
# in feature magnitude can make optimization unstable or slow.
# An epoch means one complete pass through the full training dataset.
print("-" * 50)


# Q5 - Model Evaluation and Comparison
# Decision Tree confusion matrix
cm_dt = confusion_matrix(y_test, y_test_pred_constrained)

plt.figure(figsize=(6, 4))
sns.heatmap(cm_dt, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Constrained Decision Tree")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("figures/confusion_matrix_decision_tree.png")
plt.show()

# Neural Network confusion matrix
y_test_pred_nn_prob = nn_model.predict(X_test_scaled)
y_test_pred_nn = (y_test_pred_nn_prob > 0.5).astype(int)

cm_nn = confusion_matrix(y_test, y_test_pred_nn)

plt.figure(figsize=(6, 4))
sns.heatmap(cm_nn, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Neural Network")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("figures/confusion_matrix_neural_network.png")
plt.show()

# Comment:
# I would prefer the neural network if test performance is slightly better,
# but I would prefer the constrained decision tree if interpretability is more important.
# Decision tree advantage: easy to interpret.
# Decision tree limitation: can overfit easily.
# Neural network advantage: can model complex patterns.
# Neural network limitation: less interpretable.
print("-" * 50)


# Q6 - CNN on Fashion MNIST
(X_train_fm, y_train_fm), (X_test_fm, y_test_fm) = fashion_mnist.load_data()

# Normalize
X_train_fm = X_train_fm / 255.0
X_test_fm = X_test_fm / 255.0

# Reshape to include channel dimension
X_train_fm = X_train_fm.reshape(-1, 28, 28, 1)
X_test_fm = X_test_fm.reshape(-1, 28, 28, 1)

cnn_model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(64, activation="relu"),
    Dense(10, activation="softmax")
])

cnn_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

cnn_model.fit(
    X_train_fm, y_train_fm,
    epochs=15,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

test_loss_cnn, test_acc_cnn = cnn_model.evaluate(X_test_fm, y_test_fm, verbose=0)

print("Q6")
print("CNN Test Accuracy:", test_acc_cnn)

# Comment:
# CNNs are preferred for image data because they can capture spatial patterns
# and use shared filters, which is more efficient than fully connected networks.
# The convolution layer learns local visual features such as edges, shapes,
# textures, and simple clothing patterns.
print("-" * 50)


# Q7 - CNN Error Analysis
fashion_labels = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

y_pred_probs_cnn = cnn_model.predict(X_test_fm)
y_pred_cnn = np.argmax(y_pred_probs_cnn, axis=1)

cm_cnn = confusion_matrix(y_test_fm, y_pred_cnn)

plt.figure(figsize=(8, 6))
sns.heatmap(cm_cnn, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - CNN on Fashion MNIST")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("figures/confusion_matrix_cnn.png")
plt.show()

misclassified_indices = np.where(y_pred_cnn != y_test_fm)[0]

plt.figure(figsize=(12, 4))
for i in range(3):
    idx = misclassified_indices[i]
    plt.subplot(1, 3, i + 1)
    plt.imshow(X_test_fm[idx].reshape(28, 28), cmap="gray")
    plt.title(f"True: {fashion_labels[y_test_fm[idx]]}\nPred: {fashion_labels[y_pred_cnn[idx]]}")
    plt.axis("off")

plt.tight_layout()
plt.savefig("figures/misclassified_examples.png")
plt.show()

# Comment:
# One common pattern is that visually similar clothing items,
# such as shirts, pullovers, and coats, are often confused.
# One realistic way to improve performance is to train longer
# and use additional convolution layers or dropout.
print("-" * 50)