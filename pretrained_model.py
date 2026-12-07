# =============================================


import os
import random
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Reproducibility
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

tf.config.experimental.enable_op_determinism()

print("TensorFlow version:", tf.__version__)

# Dataset paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

train_path = os.path.join(BASE_DIR, 'seg_train')
test_path = os.path.join(BASE_DIR, 'seg_test')

IMG_SIZE = (150, 150)
BATCH_SIZE = 32
NUM_CLASSES = 6

# Output directory
results_path = os.path.join(
    BASE_DIR,
    'Intel_Project_Results'
)

v2_path = os.path.join(
    results_path,
    'MobileNetV2'
)

os.makedirs(v2_path, exist_ok=True)

print("Setup completed!")



# MobileNetV2 preprocessing
preprocess_input = (
    tf.keras.applications.mobilenet_v2.preprocess_input
)


# Data Generators

train_datagen_v2 = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=15,
    zoom_range=0.1,
    horizontal_flip=True
)

# Separate generator for validation (NO augmentation)
validation_datagen_v2 = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)

# Training Generator
train_generator_v2 = train_datagen_v2.flow_from_directory(
    train_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    subset='training',
    shuffle=True,
    seed=SEED
)

# Validation Generator
validation_generator_v2 = validation_datagen_v2.flow_from_directory(
    train_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    subset='validation',
    shuffle=False,
    seed=SEED
)


# Testing generator
test_datagen_v2 = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

test_generator_v2 = test_datagen_v2.flow_from_directory(
    test_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    shuffle=False
)

print("Training images:", train_generator_v2.samples)
print("Validation images:", validation_generator_v2.samples)
print("Testing images:", test_generator_v2.samples)

# Check class mapping
assert (
    train_generator_v2.class_indices
    == validation_generator_v2.class_indices
)

assert (
    train_generator_v2.class_indices
    == test_generator_v2.class_indices
)

print("Class mappings are consistent!")
print(train_generator_v2.class_indices)



tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(SEED)

# Load pretrained MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(150, 150, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze pretrained layers
base_model.trainable = False

# Build the complete model
inputs = layers.Input(shape=(150, 150, 3))

# Extract features
x = base_model(inputs, training=False)

# Classification head
x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(
    128,
    activation='relu'
)(x)

x = layers.Dropout(0.4)(x)

outputs = layers.Dense(
    NUM_CLASSES,
    activation='softmax'
)(x)

mobilenet_v2 = models.Model(
    inputs=inputs,
    outputs=outputs
)

print("MobileNetV2 created successfully!")

# Compile
mobilenet_v2.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),

    loss='sparse_categorical_crossentropy',

    metrics=['accuracy']
)

mobilenet_v2.summary()



callbacks_v2 = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(
            v2_path,
            'best_model.keras'
        ),
        monitor='val_loss',
        save_best_only=True,
        mode='min',
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=4,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )
]

history_v2 = mobilenet_v2.fit(

    train_generator_v2,

    validation_data=validation_generator_v2,

    epochs=15,

    callbacks=callbacks_v2
)

print("MobileNetV2 training completed!")



# Accuracy
plt.figure(figsize=(10, 5))

plt.plot(
    history_v2.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history_v2.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.title('MobileNetV2 - Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.legend()
plt.grid()
plt.tight_layout()

plt.savefig(
    os.path.join(v2_path, 'accuracy.png')
)

plt.show()


# Loss
plt.figure(figsize=(10, 5))

plt.plot(
    history_v2.history['loss'],
    label='Training Loss'
)

plt.plot(
    history_v2.history['val_loss'],
    label='Validation Loss'
)

plt.title('MobileNetV2 - Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.legend()
plt.grid()
plt.tight_layout()

plt.savefig(
    os.path.join(v2_path, 'loss.png')
)

plt.show()


# Best epoch
best_epoch = (
    np.argmin(history_v2.history['val_loss']) + 1
)

best_val_accuracy = (
    history_v2.history['val_accuracy'][best_epoch - 1]
)

best_val_loss = (
    history_v2.history['val_loss'][best_epoch - 1]
)

print("Best Epoch:", best_epoch)

print(
    "Best Validation Accuracy:",
    round(best_val_accuracy * 100, 2), "%"
)

print("Best Validation Loss:", best_val_loss)


# Evaluate
test_generator_v2.reset()

test_loss, test_accuracy = mobilenet_v2.evaluate(
    test_generator_v2,
    verbose=1
)

print("\nMobileNetV2 Test Results")

print("Test Loss:", round(test_loss, 4))

print(
    "Test Accuracy:",
    round(test_accuracy * 100, 2), "%"
)


# Predictions
test_generator_v2.reset()

predictions = mobilenet_v2.predict(
    test_generator_v2,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)

y_true = test_generator_v2.classes

class_names = list(
    train_generator_v2.class_indices.keys()
)


# Classification Report
report_dict = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
)


# Save report
report_df = pd.DataFrame(report_dict).transpose()

report_df.to_csv(
    os.path.join(
        v2_path,
        'classification_report.csv'
    )
)


# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(9, 7))

disp.plot(
    cmap='Blues',
    values_format='d',
    ax=ax
)

plt.title('MobileNetV2 - Confusion Matrix')
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    os.path.join(
        v2_path,
        'confusion_matrix.png'
    ),
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# Save model
mobilenet_v2.save(
    os.path.join(
        v2_path,
        'mobilenet_v2.keras'
    )
)

# Save training history
history_df = pd.DataFrame(history_v2.history)

history_df.to_csv(
    os.path.join(
        v2_path,
        'training_history.csv'
    ),
    index=False
)

# Save class mapping
with open(
    os.path.join(v2_path, 'class_mapping.json'),
    'w'
) as file:

    json.dump(
        train_generator_v2.class_indices,
        file,
        indent=4
    )


# Final metrics
test_metrics = {
    'test_accuracy': float(test_accuracy),
    'test_loss': float(test_loss),
    'best_epoch': int(best_epoch),
    'best_validation_accuracy': float(best_val_accuracy),
    'best_validation_loss': float(best_val_loss),
    'macro_f1': float(report_dict['macro avg']['f1-score']),
    'weighted_f1': float(report_dict['weighted avg']['f1-score'])
}

with open(
    os.path.join(v2_path, 'test_metrics.json'),
    'w'
) as file:

    json.dump(test_metrics, file, indent=4)


print("=" * 45)
print("MOBILENETV2 - FINAL RESULTS")
print("=" * 45)

print("Dataset: Intel Image Classification")
print("Number of Classes:", NUM_CLASSES)

print("\nTraining Configuration")
print("Image Size:", IMG_SIZE)
print("Batch Size:", BATCH_SIZE)
print("Seed:", SEED)
print("Epochs Completed:", len(history_v2.history['accuracy']))

print("\nPerformance")

print(
    "Best Validation Accuracy:",
    round(best_val_accuracy * 100, 2), "%"
)

print(
    "Test Accuracy:",
    round(test_accuracy * 100, 2), "%"
)

print("Test Loss:", round(test_loss, 4))

print(
    "Macro F1-Score:",
    round(report_dict['macro avg']['f1-score'], 4)
)

print(
    "Weighted F1-Score:",
    round(report_dict['weighted avg']['f1-score'], 4)
)

print("\nResults saved in:")
print(v2_path)

print("=" * 45)
