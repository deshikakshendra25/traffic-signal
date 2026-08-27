import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix


# ==========================================
# SETTINGS
# ==========================================

DATASET = "dataset"

TEST_CSV = "dataset/Test.csv"

MODEL_PATH = "model/traffic_sign_model.keras"

IMG_SIZE = 32

NUM_CLASSES = 43


# ==========================================
# LOAD MODEL
# ==========================================

print("\n======================================")
print("     TRAFFIC SIGN MODEL EVALUATION")
print("======================================\n")

print("Loading trained model...")

model = load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ==========================================
# LOAD TEST DATA
# ==========================================

print("\nLoading Test.csv...")

df = pd.read_csv(
    TEST_CSV
)

print(
    "Total test images:",
    len(df)
)


# ==========================================
# LOAD TEST IMAGES
# ==========================================

X_test = []
y_test = []

print("\nLoading test images...")

for i, row in df.iterrows():

    image_path = os.path.join(
        DATASET,
        str(row["Path"])
    )

    image = cv2.imread(
        image_path
    )

    if image is None:
        continue

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    X_test.append(image)

    y_test.append(
        int(row["ClassId"])
    )


X_test = np.array(
    X_test,
    dtype=np.float32
)

y_test = np.array(
    y_test
)


# ==========================================
# NORMALIZE
# ==========================================

X_test = X_test / 255.0


print(
    "\nTest data shape:",
    X_test.shape
)


# ==========================================
# MODEL EVALUATION
# ==========================================

print("\nEvaluating model...")

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)


# ==========================================
# RESULTS
# ==========================================

print("\n======================================")
print("          EVALUATION RESULTS")
print("======================================")

print(
    "Test Accuracy: {:.2f}%".format(
        accuracy * 100
    )
)

print(
    "Test Loss: {:.4f}".format(
        loss
    )
)


# ==========================================
# PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

predictions = model.predict(
    X_test,
    verbose=1
)

predicted_classes = np.argmax(
    predictions,
    axis=1
)


# ==========================================
# CORRECT / WRONG
# ==========================================

correct = np.sum(
    predicted_classes == y_test
)

wrong = np.sum(
    predicted_classes != y_test
)


print("\nCorrect predictions:", correct)
print("Wrong predictions:", wrong)


# ==========================================
# CONFUSION MATRIX
# ==========================================

print("\nCreating confusion matrix...")

cm = confusion_matrix(
    y_test,
    predicted_classes
)


plt.figure(
    figsize=(14, 12)
)

plt.imshow(
    cm
)

plt.title(
    "Traffic Sign Classification Confusion Matrix"
)

plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "Actual Class"
)

plt.colorbar()

plt.tight_layout()

os.makedirs(
    "outputs",
    exist_ok=True
)

plt.savefig(
    "outputs/confusion_matrix.png",
    dpi=200
)

plt.show()


print("\n======================================")
print("Evaluation completed.")
print("Confusion matrix saved:")
print("outputs/confusion_matrix.png")
print("======================================")