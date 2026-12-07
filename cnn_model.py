import warnings
warnings.filterwarnings("ignore")

import os

os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd

from tensorflow.keras import layers, models # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

print("TensorFlow version:", tf.__version__)

# Set random seeds
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

# Enable deterministic operations
tf.config.experimental.enable_op_determinism()

print("Reproducibility configuration completed!")

# Get the directory where this Python file is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset paths
dataset_path = BASE_DIR

train_path = os.path.join(BASE_DIR, 'seg_train')

test_path = os.path.join(BASE_DIR, 'seg_test')

# Verify paths
print("Training path exists:", os.path.exists(train_path))
print("Testing path exists:", os.path.exists(test_path))

# Verify paths
print("Training path exists:", os.path.exists(train_path))
print("Testing path exists:", os.path.exists(test_path))

print("\nDataset folders:")
print(os.listdir(dataset_path))

classes = sorted(os.listdir(train_path))

print("Number of classes:", len(classes))
print("Classes:", classes)

train_counts = {}
test_counts = {}

for class_name in classes:

    train_counts[class_name] = len(
        os.listdir(os.path.join(train_path, class_name))
    )

    test_counts[class_name] = len(
        os.listdir(os.path.join(test_path, class_name))
    )

distribution = pd.DataFrame({
    'Class': classes,
    'Training Images': [train_counts[c] for c in classes],
    'Testing Images': [test_counts[c] for c in classes]
})

print(distribution)

print("\nTotal training images:", sum(train_counts.values()))
print("Total testing images:", sum(test_counts.values()))

distribution.set_index('Class').plot(
    kind='bar',
    figsize=(12, 6)
)

plt.title('Image Distribution Across Classes')
plt.xlabel('Class')
plt.ylabel('Number of Images')
plt.xticks(rotation=45)
plt.grid(axis='y')

plt.tight_layout()
plt.show()

from PIL import Image

plt.figure(figsize=(15, 8))

for i, class_name in enumerate(classes):

    class_path = os.path.join(train_path, class_name)

    image_name = random.choice(os.listdir(class_path))

    image_path = os.path.join(class_path, image_name)

    img = Image.open(image_path).convert('RGB')

    plt.subplot(2, 3, i + 1)

    plt.imshow(img)
    plt.title(class_name)
    plt.axis('off')

plt.tight_layout()
plt.show()

IMG_SIZE = (150, 150)
BATCH_SIZE = 32
NUM_CLASSES = 6

# Training data
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# Training generator
train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    subset='training',
    shuffle=True,
    seed=SEED
)

# Validation generator
validation_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    subset='validation',
    shuffle=False,
    seed=SEED
)

# Testing generator
test_datagen = ImageDataGenerator(
    rescale=1./255
)

test_generator = test_datagen.flow_from_directory(
    test_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    shuffle=False
)

print("Training images:", train_generator.samples)
print("Validation images:", validation_generator.samples)
print("Testing images:", test_generator.samples)

print("\nClass mapping:")
print(train_generator.class_indices)

assert train_generator.class_indices == validation_generator.class_indices
assert train_generator.class_indices == test_generator.class_indices

print("All class mappings are consistent!")

images, labels = next(train_generator)

plt.figure(figsize=(12, 8))

for i in range(9):

    plt.subplot(3, 3, i + 1)

    plt.imshow(images[i])

    class_name = list(train_generator.class_indices.keys())[
        int(labels[i])
    ]

    plt.title(class_name)
    plt.axis('off')

plt.tight_layout()
plt.show()

# Clear previous Keras models
tf.keras.backend.clear_session()

# Reset seeds before model initialization
tf.keras.utils.set_random_seed(SEED)

custom_cnn_v1 = models.Sequential([

    layers.Input(shape=(150, 150, 3)),

    # First convolutional block
    layers.Conv2D(
        32, (3, 3),
        activation='relu',
        padding='same'
    ),

    layers.MaxPooling2D((2, 2)),

    # Second convolutional block
    layers.Conv2D(
        64, (3, 3),
        activation='relu',
        padding='same'
    ),

    layers.MaxPooling2D((2, 2)),

    # Third convolutional block
    layers.Conv2D(
        128, (3, 3),
        activation='relu',
        padding='same'
    ),

    layers.MaxPooling2D((2, 2)),

    # Classification layers
    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation='relu'),

    layers.Dropout(0.5),

    layers.Dense(6, activation='softmax')
])

print("Custom CNN V1 created successfully!")

custom_cnn_v1.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss='sparse_categorical_crossentropy',

    metrics=['accuracy']
)

custom_cnn_v1.summary()

results_path = os.path.join(BASE_DIR, 'Intel_Project_Results')

os.makedirs(results_path, exist_ok=True)

os.makedirs(results_path, exist_ok=True)

v1_path = os.path.join(results_path, 'CNN_V1')

os.makedirs(v1_path, exist_ok=True)

callbacks_v1 = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(v1_path, 'best_model.keras'),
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
    )
]

history_v1 = custom_cnn_v1.fit(

    train_generator,

    validation_data=validation_generator,

    epochs=20,

    callbacks=callbacks_v1
)

plt.figure(figsize=(10, 5))

plt.plot(
    history_v1.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history_v1.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.title('Custom CNN V1 - Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.legend()
plt.grid()

plt.show()

plt.figure(figsize=(10, 5))

plt.plot(
    history_v1.history['loss'],
    label='Training Loss'
)

plt.plot(
    history_v1.history['val_loss'],
    label='Validation Loss'
)

plt.title('Custom CNN V1 - Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.legend()
plt.grid()

plt.show()

best_epoch = np.argmin(history_v1.history['val_loss']) + 1

best_val_accuracy = history_v1.history['val_accuracy'][best_epoch - 1]

best_val_loss = history_v1.history['val_loss'][best_epoch - 1]

print("Best Epoch:", best_epoch)
print("Best Validation Accuracy:", best_val_accuracy)
print("Best Validation Loss:", best_val_loss)

# Save best-weight model
custom_cnn_v1.save(
    os.path.join(v1_path, 'custom_cnn_v1.keras')
)

# Save training history
history_df = pd.DataFrame(history_v1.history)

history_df.to_csv(
    os.path.join(v1_path, 'training_history.csv'),
    index=False
)

print("Model and training history saved successfully!")

import json

class_mapping = train_generator.class_indices

with open(
    os.path.join(v1_path, 'class_mapping.json'),
    'w'
) as file:

    json.dump(class_mapping, file, indent=4)

test_generator.reset()

test_loss, test_accuracy = custom_cnn_v1.evaluate(
    test_generator,
    verbose=1
)

print("\nCustom CNN V1 Test Results")

print("Test Loss:", round(test_loss, 4))

print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

test_metrics = {
    'test_accuracy': float(test_accuracy),
    'test_loss': float(test_loss),
    'best_epoch': int(best_epoch),
    'best_validation_accuracy': float(best_val_accuracy),
    'best_validation_loss': float(best_val_loss)
}

with open(
    os.path.join(v1_path, 'test_metrics.json'),
    'w'
) as file:

    json.dump(test_metrics, file, indent=4)

test_generator.reset()

predictions = custom_cnn_v1.predict(
    test_generator,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)

y_true = test_generator.classes

class_names = list(train_generator.class_indices.keys())

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4
)

print(report)

report_dict = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    output_dict=True
)

report_df = pd.DataFrame(report_dict).transpose()

report_df.to_csv(
    os.path.join(v1_path, 'classification_report.csv')
)

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(9, 7))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    cmap='Blues',
    values_format='d'
)

plt.title('Custom CNN V1 - Confusion Matrix')

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()

plt.figure(figsize=(9, 7))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    cmap='Blues',
    values_format='d'
)

plt.title('Custom CNN V1 - Confusion Matrix')

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    os.path.join(v1_path, 'confusion_matrix.png'),
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("=" * 45)
print("CUSTOM CNN V1 - FINAL RESULTS")
print("=" * 45)

print("Dataset: Intel Image Classification")
print("Number of Classes:", NUM_CLASSES)

print("\nTraining Configuration")
print("Image Size:", IMG_SIZE)
print("Batch Size:", BATCH_SIZE)
print("Seed:", SEED)
print("Epochs Completed:", len(history_v1.history['accuracy']))

print("\nPerformance")
print("Best Validation Accuracy:",
      round(best_val_accuracy * 100, 2), "%")

print("Test Accuracy:",
      round(test_accuracy * 100, 2), "%")

print("Test Loss:",
      round(test_loss, 4))

print("\nMacro F1-Score:",
      round(report_dict['macro avg']['f1-score'], 4))

print("\nWeighted F1-Score:",
      round(report_dict['weighted avg']['f1-score'], 4))

print("\nAll experiment files saved in:")
print(v1_path)

print("=" * 45)
