import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model


# ==========================================
# SETTINGS
# ==========================================

MODEL_PATH = "model/traffic_sign_model.keras"
TEST_CSV = "dataset/Test.csv"

IMG_SIZE = 32
NUMBER_OF_IMAGES = 9


# ==========================================
# TRAFFIC SIGN NAMES
# ==========================================

classes = {
    0: "Speed Limit 20",
    1: "Speed Limit 30",
    2: "Speed Limit 50",
    3: "Speed Limit 60",
    4: "Speed Limit 70",
    5: "Speed Limit 80",
    6: "End Speed Limit 80",
    7: "Speed Limit 100",
    8: "Speed Limit 120",
    9: "No Passing",
    10: "No Passing >3.5t",
    11: "Right of Way",
    12: "Priority Road",
    13: "Yield",
    14: "STOP",
    15: "No Vehicles",
    16: "Vehicles >3.5t",
    17: "No Entry",
    18: "General Caution",
    19: "Curve Left",
    20: "Curve Right",
    21: "Double Curve",
    22: "Bumpy Road",
    23: "Slippery Road",
    24: "Road Narrows",
    25: "Road Work",
    26: "Traffic Signals",
    27: "Pedestrians",
    28: "Children Crossing",
    29: "Bicycles",
    30: "Ice/Snow",
    31: "Wild Animals",
    32: "End Speed Limits",
    33: "Turn Right",
    34: "Turn Left",
    35: "Ahead Only",
    36: "Straight or Right",
    37: "Straight or Left",
    38: "Keep Right",
    39: "Keep Left",
    40: "Roundabout",
    41: "End No Passing",
    42: "End No Passing >3.5t"
}


# ==========================================
# LOAD MODEL
# ==========================================

print("Loading trained model...")

model = load_model(MODEL_PATH)

print("Model loaded successfully.")


# ==========================================
# LOAD TEST DATA
# ==========================================

df = pd.read_csv(TEST_CSV)

print("Total test images:", len(df))


# ==========================================
# GET 9 DIFFERENT CLASSES
# ==========================================

selected = []

used_classes = set()

for _, row in df.iterrows():

    class_id = int(row["ClassId"])

    if class_id not in used_classes:

        selected.append(row)

        used_classes.add(class_id)

    if len(selected) == 9:
        break


# ==========================================
# CREATE 3 x 3 OUTPUT
# ==========================================

plt.figure(figsize=(14, 12))


# ==========================================
# PREDICT 9 IMAGES
# ==========================================

for i, row in enumerate(selected):

    image_path = os.path.join(
        "dataset",
        str(row["Path"])
    )

    actual_class = int(row["ClassId"])

    # Load original image
    image = cv2.imread(image_path)

    if image is None:
        continue

    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


    # ======================================
    # PREPROCESS
    # ======================================

    resized = cv2.resize(
        image_rgb,
        (IMG_SIZE, IMG_SIZE)
    )

    normalized = resized / 255.0

    input_image = np.expand_dims(
        normalized,
        axis=0
    )


    # ======================================
    # PREDICTION
    # ======================================

    prediction = model.predict(
        input_image,
        verbose=0
    )

    predicted_class = np.argmax(prediction)

    confidence = np.max(prediction) * 100


    # ======================================
    # NAMES
    # ======================================

    actual_name = classes[actual_class]

    predicted_name = classes[predicted_class]


    # ======================================
    # TERMINAL OUTPUT
    # ======================================

    print("\n------------------------------")

    print("Image", i + 1)

    print("Actual    :", actual_name)

    print("Predicted :", predicted_name)

    print(
        "Confidence: {:.2f}%".format(
            confidence
        )
    )


    # ======================================
    # DISPLAY TRAFFIC SIGN
    # ======================================

    plt.subplot(
        3,
        3,
        i + 1
    )

    plt.imshow(image_rgb)

    plt.title(
        "Actual: {}\nPredicted: {}\nConfidence: {:.1f}%".format(
            actual_name,
            predicted_name,
            confidence
        ),
        fontsize=9
    )

    plt.axis("off")


# ==========================================
# FINAL DISPLAY
# ==========================================

plt.suptitle(
    "Traffic Sign Recognition Using CNN",
    fontsize=18
)

plt.tight_layout(
    rect=[0, 0, 1, 0.95]
)


# ==========================================
# SAVE IMAGE
# ==========================================

os.makedirs(
    "outputs",
    exist_ok=True
)

plt.savefig(
    "outputs/9_traffic_sign_predictions.png",
    dpi=200,
    bbox_inches="tight"
)


# ==========================================
# SHOW
# ==========================================

plt.show()


print("\n====================================")
print("PREDICTION COMPLETED")
print("====================================")

print(
    "9 different traffic signs displayed."
)

print(
    "Saved as:"
)

print(
    "outputs/9_traffic_sign_predictions.png"
)

print("====================================")