import os
import random
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models #type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator  #type: ignore
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)

tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()

print("TensorFlow version:", tf.__version__)
print("Reproducibility configuration completed!")

# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

train_path = os.path.join(BASE_DIR, "seg_train")
test_path = os.path.join(BASE_DIR, "seg_test")

IMG_SIZE = (150, 150)
BATCH_SIZE = 32
NUM_CLASSES = 6
TOTAL_EPOCHS = 20
INITIAL_EPOCHS = 6

FINE_TUNE_EPOCHS = TOTAL_EPOCHS - INITIAL_EPOCHS


if not os.path.exists(train_path) or not os.path.exists(test_path):
    raise FileNotFoundError("Dataset folders were not found!")

# ============================================================

results_path = os.path.join(
    BASE_DIR,
    "Intel_Project_Results"
)

v2_path = os.path.join(
    results_path,
    "MobileNetV2_Optimized"
)

os.makedirs(v2_path, exist_ok=True)

print("Setup completed!")

preprocess_input = (
    tf.keras.applications.mobilenet_v2.preprocess_input
)

# ============================================================

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=12,
    zoom_range=0.1,
    width_shift_range=0.08,
    height_shift_range=0.08,
    horizontal_flip=True
)

validation_datagen = ImageDataGenerator(  # WITHOUT augmentation
    preprocessing_function=preprocess_input,
    validation_split=0.2
)

test_datagen = ImageDataGenerator(   # WITHOUT augmentation
    preprocessing_function=preprocess_input
)

# ============================================================

train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="sparse",
    subset="training",
    shuffle=True,
    seed=SEED
)

validation_generator = validation_datagen.flow_from_directory(
    train_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="sparse",
    subset="validation",
    shuffle=False,
    seed=SEED
)


test_generator = test_datagen.flow_from_directory(
    test_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="sparse",
    shuffle=False
)

print("\nTraining images:", train_generator.samples)
print("Validation images:", validation_generator.samples)
print("Testing images:", test_generator.samples)

# ============================================================

assert train_generator.class_indices == validation_generator.class_indices
assert train_generator.class_indices == test_generator.class_indices

print("\nClass mappings are consistent!")
print(train_generator.class_indices)

# ============================================================

tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(SEED)


# ============================================================
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(150, 150, 3),
    include_top=False,
    weights="imagenet"
)


# freeze all pretrained layers

base_model.trainable = False

print("\nMobileNetV2 pretrained model loaded!")
print("Base model layers:", len(base_model.layers))



# ============================================================

inputs = layers.Input(
    shape=(150, 150, 3)
)


# Feature extraction
x = base_model(
    inputs,
    training=False
)


# Classification head
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(
    256,
    activation="relu"
)(x)

x = layers.BatchNormalization()(x)
x = layers.Dropout(0.35)(x)

outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)


mobilenet_v2 = models.Model(
    inputs=inputs,
    outputs=outputs,
    name="MobileNetV2_Optimized"
)

print("\nOptimized MobileNetV2 created successfully!")

# ============================================================

mobilenet_v2.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),

    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
print("\nPhase 1 model compiled!")
mobilenet_v2.summary()

# ============================================================

best_model_path = os.path.join(
    v2_path,
    "best_model.keras"
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=best_model_path,
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)

# ============================================================

print("\n" + "=" * 50)
print("PHASE 1 - INITIAL TRAINING")
print("=" * 50)

history_phase1 = mobilenet_v2.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=INITIAL_EPOCHS,
    callbacks=[checkpoint]
)
print("\nPhase 1 completed!")

# ============================================================

print("\n" + "=" * 50)
print("PHASE 2 - FINE-TUNING")
print("=" * 50)

# Unfreeze 
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

print("\nBase model layers:", len(base_model.layers))

print(
    "Trainable base model layers:",
    sum(
        1 for layer in base_model.layers
        if layer.trainable
    )
)

mobilenet_v2.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nFine-tuning model compiled!")

# ============================================================

fine_tune_callbacks = [

    checkpoint,

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    )

]

# ============================================================

history_phase2 = mobilenet_v2.fit(
    train_generator,
    validation_data=validation_generator,
    initial_epoch=INITIAL_EPOCHS,
    epochs=TOTAL_EPOCHS,
    callbacks=fine_tune_callbacks
)
print("\nFine-tuning completed!")

# ============================================================

combined_history = {}

for key in history_phase1.history:
    combined_history[key] = (
        history_phase1.history[key]
        + history_phase2.history[key])


history_df = pd.DataFrame(combined_history)

history_df.to_csv(
    os.path.join(
        v2_path,
        "training_history.csv"
    ),
    index=False
)
print("\nCombined training history saved!")

# ============================================================
best_model = tf.keras.models.load_model(
    best_model_path
)

print("\nBest model loaded successfully!")

best_model.save(
    os.path.join(
        v2_path,
        "mobilenet_v2_optimized.keras"
    )
)

# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    combined_history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    combined_history["val_accuracy"],
    label="Validation Accuracy"
)

plt.axvline(
    x=INITIAL_EPOCHS - 0.5,
    linestyle="--",
    label="Fine-tuning starts")

plt.title("Optimized MobileNetV2 - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(
    os.path.join(
        v2_path,
        "accuracy.png"
    ),
    dpi=300
)
plt.show()

# ============================================================

plt.figure(figsize=(10, 5))
plt.plot(
    combined_history["loss"],
    label="Training Loss"
)

plt.plot(
    combined_history["val_loss"],
    label="Validation Loss"
)

plt.axvline(
    x=INITIAL_EPOCHS - 0.5,
    linestyle="--",
    label="Fine-tuning starts"
)

plt.title("Optimized MobileNetV2 - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(
    os.path.join(
        v2_path,
        "loss.png"
    ),
    dpi=300
)
plt.show()

# ============================================================

best_epoch = (np.argmin(combined_history["val_loss"]) + 1)
best_val_accuracy = (combined_history["val_accuracy"][best_epoch - 1])
best_val_loss = (combined_history["val_loss"][best_epoch - 1])

print("\nBest Epoch:", best_epoch)
print("Best Validation Accuracy:",round(best_val_accuracy * 100, 2),"%")
print("Best Validation Loss:",round(best_val_loss, 4))

# ============================================================

print("\nEvaluating Validation Data...")

validation_generator.reset()

val_loss, val_accuracy = best_model.evaluate(
    validation_generator,
    verbose=1
)

print("\nValidation Results")
print("Validation Accuracy:",round(val_accuracy * 100, 2),"%")

print("Validation Loss:",round(val_loss, 4))

# ============================================================

print("\nEvaluating Test Data...")

test_generator.reset()

test_loss, test_accuracy = best_model.evaluate(
    test_generator,
    verbose=1
)

print("\nOptimized MobileNetV2 Test Results")
print("Test Accuracy:",round(test_accuracy * 100, 2),"%")
print("Test Loss:",round(test_loss, 4))

# ============================================================
test_generator.reset()

predictions = best_model.predict(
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

fig, ax = plt.subplots(figsize=(9, 7))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)
disp.plot(
    cmap="Blues",
    values_format="d",
    ax=ax
)
plt.title("Optimized MobileNetV2 - Confusion Matrix")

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

    "model": "MobileNetV2 Optimized",

    "image_size": list(IMG_SIZE),

    "batch_size": BATCH_SIZE,

    "total_epochs": TOTAL_EPOCHS,

    "initial_training_epochs": INITIAL_EPOCHS,

    "fine_tuning_epochs": FINE_TUNE_EPOCHS,

    "epochs_completed": len(
        combined_history["accuracy"]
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

    "macro_f1": float(
        report_dict["macro avg"]["f1-score"]
    ),

    "weighted_f1": float(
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


# FINAL RESULTS

print("\n" + "=" * 50)
print("OPTIMIZED MOBILENETV2 - FINAL RESULTS")
print("=" * 50)
print("\nDataset: Intel Image Classification")
print("Number of Classes:", NUM_CLASSES)
print("\nTraining Configuration")

print("Image Size:", IMG_SIZE)
print("Batch Size:", BATCH_SIZE)
print("Seed:", SEED)
print("Total Epochs:", TOTAL_EPOCHS)
print("Initial Training Epochs:", INITIAL_EPOCHS)
print("Fine-Tuning Epochs:", FINE_TUNE_EPOCHS)
print("Epochs Completed:",len(combined_history["accuracy"]))

print("\nPerformance")
print("Best Validation Accuracy:",round(best_val_accuracy * 100, 2),"%")
print("Best Validation Loss:",round(best_val_loss, 4))
print("Test Accuracy:",round(test_accuracy * 100, 2),"%")

print("Test Loss:",round(test_loss, 4))
print("Macro F1-Score:",round(report_dict["macro avg"]["f1-score"],4))
print("Weighted F1-Score:",round(report_dict["weighted avg"]["f1-score"],4))

print("\nResults saved in:")
print(v2_path)
print("=" * 50)
print("OPTIMIZED MOBILENETV2 COMPLETED SUCCESSFULLY!")
print("=" * 50)
