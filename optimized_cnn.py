import warnings
warnings.filterwarnings("ignore")

import os
import json
import random

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image

from tensorflow.keras import layers, models  # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================

print("TensorFlow version:", tf.__version__)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

tf.config.experimental.enable_op_determinism()

print("Reproducibility configuration completed!")



# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

train_path = os.path.join(BASE_DIR, "seg_train")
test_path = os.path.join(BASE_DIR, "seg_test")

print("Training path exists:", os.path.exists(train_path))
print("Testing path exists:", os.path.exists(test_path))

if not os.path.exists(train_path) or not os.path.exists(test_path):
    raise FileNotFoundError(
        "Dataset folders seg_train and seg_test must exist "
        "in the same directory as this Python file."
    )

print("\nDataset folders:")
print(os.listdir(BASE_DIR))

# ============================================================

classes = sorted([
    folder for folder in os.listdir(train_path)
    if os.path.isdir(os.path.join(train_path, folder))
])

NUM_CLASSES = len(classes)

print("\nNumber of classes:", NUM_CLASSES)
print("Classes:", classes)

train_counts = {}
test_counts = {}

for class_name in classes:

    train_class_path = os.path.join(train_path, class_name)
    test_class_path = os.path.join(test_path, class_name)

    train_counts[class_name] = len([
        f for f in os.listdir(train_class_path)
        if os.path.isfile(os.path.join(train_class_path, f))
    ])

    test_counts[class_name] = len([
        f for f in os.listdir(test_class_path)
        if os.path.isfile(os.path.join(test_class_path, f))
    ])


distribution = pd.DataFrame({

    "Class": classes,

    "Training Images": [
        train_counts[c] for c in classes
    ],

    "Testing Images": [
        test_counts[c] for c in classes
    ]

})

print("\nImage Distribution:")
print(distribution)

print("\nTotal training images:",
      sum(train_counts.values()))

print("Total testing images:",
      sum(test_counts.values()))

# ============================================================

distribution.set_index("Class").plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Image Distribution Across Classes")
plt.xlabel("Class")
plt.ylabel("Number of Images")
plt.xticks(rotation=45)
plt.grid(axis="y")

plt.tight_layout()
plt.show()

# ============================================================

plt.figure(figsize=(15, 8))

for i, class_name in enumerate(classes):

    class_path = os.path.join(train_path, class_name)

    image_name = random.choice(os.listdir(class_path))

    image_path = os.path.join(class_path, image_name)

    img = Image.open(image_path).convert("RGB")

    plt.subplot(2, 3, i + 1)

    plt.imshow(img)
    plt.title(class_name)
    plt.axis("off")

plt.tight_layout()
plt.show()

# ============================================================

IMG_SIZE = (150, 150)
BATCH_SIZE = 32

# Training and validation generators
# 80% training and 20% validation

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)


# Training generator

train_generator = train_datagen.flow_from_directory(

    train_path,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="sparse",

    subset="training",

    shuffle=True,

    seed=SEED
)


# Validation generator

validation_generator = train_datagen.flow_from_directory(

    train_path,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="sparse",

    subset="validation",

    shuffle=False,

    seed=SEED
)


# Testing generator

test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

test_generator = test_datagen.flow_from_directory(

    test_path,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="sparse",

    shuffle=False
)

# ============================================================

print("\nTraining images:", train_generator.samples)

print("Validation images:",
      validation_generator.samples)

print("Testing images:", test_generator.samples)


print("\nClass mapping:")

print(train_generator.class_indices)


assert (
    train_generator.class_indices
    == validation_generator.class_indices
)

assert (
    train_generator.class_indices
    == test_generator.class_indices
)

print("All class mappings are consistent!")

# ============================================================

images, labels = next(train_generator)

plt.figure(figsize=(12, 8))

for i in range(9):

    plt.subplot(3, 3, i + 1)

    plt.imshow(images[i])

    class_name = list(
        train_generator.class_indices.keys()
    )[int(labels[i])]

    plt.title(class_name)

    plt.axis("off")

plt.tight_layout()
plt.show()

# Reset generator before training
train_generator.reset()

# ============================================================

tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(SEED)

# ============================================================

data_augmentation = models.Sequential([

    layers.RandomFlip("horizontal"),

    layers.RandomRotation(0.08),

    layers.RandomZoom(0.1),

    layers.RandomTranslation(
        height_factor=0.08,
        width_factor=0.08
    ),

    layers.RandomContrast(0.1)

], name="data_augmentation")


print("\nData Augmentation created successfully!")

# ============================================================

custom_cnn_v2 = models.Sequential([

    layers.Input(shape=(150, 150, 3)),

    data_augmentation,

    # -------------------------

    layers.Conv2D(
        32,
        (3, 3),
        padding="same",
        use_bias=False
    ),

    layers.BatchNormalization(),
    layers.Activation("relu"),


    layers.Conv2D(
        32,
        (3, 3),
        padding="same",
        use_bias=False
    ),

    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.15),

    # -------------------------

    layers.Conv2D(
        64,
        (3, 3),
        padding="same",
        use_bias=False
    ),

    layers.BatchNormalization(),
    layers.Activation("relu"),

    layers.Conv2D(
        64,
        (3, 3),
        padding="same",
        use_bias=False
    ),

    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.20),

    # -------------------------

    layers.Conv2D(
        128,
        (3, 3),
        padding="same",
        use_bias=False
    ),

    layers.BatchNormalization(),
    layers.Activation("relu"),

    layers.Conv2D(
        128,
        (3, 3),
        padding="same",
        use_bias=False
    ),

    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # -------------------------

    layers.Conv2D(
        256,
        (3, 3),
        padding="same",
        use_bias=False
    ),

    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.30),

    # -------------------------

    layers.GlobalAveragePooling2D(),

    layers.Dense(
        256,
        activation="relu"
    ),

    layers.BatchNormalization(),
    layers.Dropout(0.4),

    layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])

print("\nCustom CNN V2 created successfully!")

custom_cnn_v2.summary()

# ============================================================

custom_cnn_v2.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0003
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel compiled successfully!")

# ============================================================

results_path = os.path.join(
    BASE_DIR,
    "Intel_Project_Results"
)

os.makedirs(results_path, exist_ok=True)

v2_path = os.path.join(
    results_path,
    "CNN_V2"
)

os.makedirs(v2_path, exist_ok=True)

# ============================================================

callbacks_v2 = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(
            v2_path,
            "best_model.keras"
        ),
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=7,
        restore_best_weights=True,
        verbose=1
    )
]

# ============================================================

print("\nStarting CNN V2 Training...")

history_v2 = custom_cnn_v2.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=35,
    callbacks=callbacks_v2
)

print("\nCNN V2 Training Completed!")

# ============================================================

custom_cnn_v2.save(
    os.path.join(
        v2_path,
        "custom_cnn_v2.keras"
    )
)

print("Model saved successfully!")

# ============================================================

history_df = pd.DataFrame(
    history_v2.history
)

history_df.to_csv(
    os.path.join(
        v2_path,
        "training_history.csv"
    ),
    index=False
)

print("Training history saved successfully!")
# ============================================================

plt.figure(figsize=(10, 5))
plt.plot(
    history_v2.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history_v2.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Custom CNN V2 - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(
    os.path.join(
        v2_path,
        "accuracy_graph.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ============================================================

plt.figure(figsize=(10, 5))
plt.plot(
    history_v2.history["loss"],
    label="Training Loss"
)

plt.plot(
    history_v2.history["val_loss"],
    label="Validation Loss"
)

plt.title("Custom CNN V2 - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(
    os.path.join(
        v2_path,
        "loss_graph.png"
    ),
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# ============================================================

best_epoch = (
    np.argmin(history_v2.history["val_loss"]) + 1
)
best_val_accuracy = (
    history_v2.history["val_accuracy"][best_epoch - 1]
)
best_val_loss = (
    history_v2.history["val_loss"][best_epoch - 1]
)

print("\nBest Epoch:", best_epoch)
print(
    "Best Validation Accuracy:",
    round(best_val_accuracy * 100, 2),
    "%"
)
print(
    "Best Validation Loss:",
    round(best_val_loss, 4)
)

# ============================================================

print("\nEvaluating Validation Data...")

val_loss, val_accuracy = custom_cnn_v2.evaluate(
    validation_generator,
    verbose=1
)

print("\nValidation Results")
print(
    "Validation Accuracy:",
    round(val_accuracy * 100, 2),
    "%"
)
print(
    "Validation Loss:",
    round(val_loss, 4)
)

# ============================================================

print("\nEvaluating Test Data...")

test_generator.reset()
test_loss, test_accuracy = custom_cnn_v2.evaluate(
    test_generator,
    verbose=1
)


print("\nCustom CNN V2 Test Results")
print(
    "Test Accuracy:",
    round(test_accuracy * 100, 2),
    "%"
)
print(
    "Test Loss:",
    round(test_loss, 4)
)

# ============================================================

test_generator.reset()

predictions = custom_cnn_v2.predict(
    test_generator,
    verbose=1
)

y_pred = np.argmax(
    predictions,
    axis=1
)

y_true = test_generator.classes

class_names = list(
    train_generator.class_indices.keys()
)

# ============================================================

report = classification_report(

    y_true,
    y_pred,
    target_names=class_names,
    digits=4,
    zero_division=0
)

print("\nClassification Report")
print(report)

report_dict = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(
    report_dict
).transpose()

report_df.to_csv(
    os.path.join(
        v2_path,
        "classification_report.csv"
    )
)

# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

plt.figure(figsize=(9, 7))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Custom CNN V2 - Confusion Matrix")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(
    os.path.join(
        v2_path,
        "confusion_matrix.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
# ============================================================

class_mapping = train_generator.class_indices

with open(
    os.path.join(
        v2_path,
        "class_mapping.json"
    ),
    "w"
) as file:

    json.dump(
        class_mapping,
        file,
        indent=4
    )

# ============================================================

test_metrics = {
    "model": "Custom CNN V2",
    "image_size": list(IMG_SIZE),
    "batch_size": BATCH_SIZE,
    "epochs_completed": len(
        history_v2.history["accuracy"]
    ),
    "best_epoch": int(best_epoch),
    "best_validation_accuracy": float(
        best_val_accuracy
    ),
    "best_validation_loss": float(
        best_val_loss
    ),
    "validation_accuracy": float(
        val_accuracy
    ),
    "validation_loss": float(
        val_loss
    ),
    "test_accuracy": float(
        test_accuracy
    ),
    "test_loss": float(
        test_loss
    ),
    "macro_f1_score": float(
        report_dict["macro avg"]["f1-score"]
    ),
    "weighted_f1_score": float(
        report_dict["weighted avg"]["f1-score"]
    )
}


with open(
    os.path.join(
        v2_path,
        "test_metrics.json"
    ),
    "w"
) as file:
    json.dump(
        test_metrics,
        file,
        indent=4
    )

# ============================================================

print("\n" + "=" * 50)
print("CUSTOM CNN V2 - FINAL RESULTS")
print("=" * 50)
print("\nDataset: Intel Image Classification")
print("Number of Classes:", NUM_CLASSES)


print("\nTraining Configuration")
print("Image Size:", IMG_SIZE)
print("Batch Size:", BATCH_SIZE)
print("Seed:", SEED)
print(
    "Epochs Completed:",
    len(history_v2.history["accuracy"])
)
print("\nPerformance")
print(
    "Best Validation Accuracy:",
    round(best_val_accuracy * 100, 2),
    "%"
)
print(
    "Best Validation Loss:",
    round(best_val_loss, 4)
)
print(
    "Test Accuracy:",
    round(test_accuracy * 100, 2),
    "%"
)
print(
    "Test Loss:",
    round(test_loss, 4)
)
print(
    "Macro F1-Score:",
    round(
        report_dict["macro avg"]["f1-score"],
        4
    )
)
print(
    "Weighted F1-Score:",
    round(
        report_dict["weighted avg"]["f1-score"],
        4
    )
)
print("\nAll experiment files saved in:")
print(v2_path)
print("=" * 50)
print("CNN V2 EXPERIMENT COMPLETED SUCCESSFULLY!")
print("=" * 50)