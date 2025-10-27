import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from datetime import datetime

tf.random.set_seed(42)
np.random.seed(42)

IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 16  
EPOCHS = 50
LEARNING_RATE = 0.0001

TRAIN_DIR = "train"
TEST_DIR = "test"

if not os.path.exists(TRAIN_DIR):
    raise FileNotFoundError(f"Training directory '{TRAIN_DIR}' not found!")
if not os.path.exists(TEST_DIR):
    raise FileNotFoundError(f"Test directory '{TEST_DIR}' not found!")

num_classes = len(os.listdir(TRAIN_DIR))
print(f"Number of classes: {num_classes}")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
    validation_split=0.15  
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

validation_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

class_names = list(train_generator.class_indices.keys())
print("Class names:", class_names)

from collections import Counter
class_counts = Counter(train_generator.classes)
total_samples = sum(class_counts.values())
class_weights = {i: total_samples / (num_classes * count) 
                 for i, count in class_counts.items()}
print("Class weights calculated for imbalanced data")

# Build improved model using ResNet50V2 (more stable than EfficientNet)
print("\nBuilding model with ResNet50V2...")
base_model = ResNet50V2(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights='imagenet'
)

# Initially freeze the base model
base_model.trainable = False

# Add improved custom classifier with more regularization
inputs = keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(512, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001))(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation='softmax')(x)

model = keras.Model(inputs, outputs)

# Compile with initial settings
model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy', 
             keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy'),
             keras.metrics.Precision(name='precision'),
             keras.metrics.Recall(name='recall')]
)

# Display model architecture
print("\nModel Summary:")
model.summary()

# Enhanced callbacks
timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
log_dir = f'logs/{timestamp}'
os.makedirs('logs', exist_ok=True)

callbacks = [
    ModelCheckpoint(
        'best_skin_disease_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    EarlyStopping(
        monitor='val_loss',
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=3,
        min_lr=1e-7,
        verbose=1
    ),
    TensorBoard(log_dir=log_dir)
]

# Phase 1: Train with frozen base model
print("\n" + "="*70)
print("PHASE 1: Training with frozen base model")
print("="*70)
history_phase1 = model.fit(
    train_generator,
    epochs=15,
    validation_data=validation_generator,
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=1
)

# Phase 2: Fine-tuning - unfreeze top layers of base model
print("\n" + "="*70)
print("PHASE 2: Fine-tuning top layers")
print("="*70)

base_model.trainable = True
# Freeze early layers, only train top layers
fine_tune_at = len(base_model.layers) - 30
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

print(f"Unfreezing last {len(base_model.layers) - fine_tune_at} layers for fine-tuning")

# Recompile with lower learning rate for fine-tuning
model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE * 0.1),
    loss='categorical_crossentropy',
    metrics=['accuracy', 
             keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy'),
             keras.metrics.Precision(name='precision'),
             keras.metrics.Recall(name='recall')]
)

# Continue training with fine-tuning
history_phase2 = model.fit(
    train_generator,
    epochs=EPOCHS,
    initial_epoch=len(history_phase1.history['loss']),
    validation_data=validation_generator,
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=1
)

# Combine histories
history = {}
for key in history_phase1.history.keys():
    history[key] = history_phase1.history[key] + history_phase2.history[key]

# Evaluate on test set
print("\n" + "="*70)
print("Final Evaluation on Test Set")
print("="*70)
test_results = model.evaluate(test_generator, verbose=1)
print(f"\nTest accuracy: {test_results[1]:.4f}")
print(f"Test top-3 accuracy: {test_results[2]:.4f}")
print(f"Test precision: {test_results[3]:.4f}")
print(f"Test recall: {test_results[4]:.4f}")

# Plot enhanced training history
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Accuracy plot
axes[0, 0].plot(history['accuracy'], label='Training Accuracy', linewidth=2)
axes[0, 0].plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2)
axes[0, 0].axvline(x=15, color='r', linestyle='--', label='Fine-tuning starts', alpha=0.7)
axes[0, 0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Accuracy')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Loss plot
axes[0, 1].plot(history['loss'], label='Training Loss', linewidth=2)
axes[0, 1].plot(history['val_loss'], label='Validation Loss', linewidth=2)
axes[0, 1].axvline(x=15, color='r', linestyle='--', label='Fine-tuning starts', alpha=0.7)
axes[0, 1].set_title('Model Loss', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Loss')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Top-3 Accuracy plot
axes[1, 0].plot(history['top_3_accuracy'], label='Training Top-3 Accuracy', linewidth=2)
axes[1, 0].plot(history['val_top_3_accuracy'], label='Validation Top-3 Accuracy', linewidth=2)
axes[1, 0].axvline(x=15, color='r', linestyle='--', label='Fine-tuning starts', alpha=0.7)
axes[1, 0].set_title('Top-3 Accuracy', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Top-3 Accuracy')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Precision & Recall plot
axes[1, 1].plot(history['precision'], label='Training Precision', linewidth=2)
axes[1, 1].plot(history['recall'], label='Training Recall', linewidth=2)
axes[1, 1].plot(history['val_precision'], label='Val Precision', linewidth=2, linestyle='--')
axes[1, 1].plot(history['val_recall'], label='Val Recall', linewidth=2, linestyle='--')
axes[1, 1].axvline(x=15, color='r', linestyle='--', alpha=0.7)
axes[1, 1].set_title('Precision & Recall', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Score')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history_improved.png', dpi=300, bbox_inches='tight')
print("\nTraining history plot saved as 'training_history_improved.png'")
plt.show()

# Detailed predictions and analysis
print("\nGenerating detailed predictions...")
test_generator.reset()
predictions = model.predict(test_generator, verbose=1)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_generator.classes

# Classification report with more details
print("\n" + "="*70)
print("Classification Report")
print("="*70)
report = classification_report(
    true_classes, 
    predicted_classes, 
    target_names=class_names,
    digits=4
)
print(report)

# Save classification report
with open('classification_report.txt', 'w') as f:
    f.write(report)
print("Classification report saved as 'classification_report.txt'")

# Enhanced confusion matrix
print("\nGenerating confusion matrix...")
cm = confusion_matrix(true_classes, predicted_classes)

plt.figure(figsize=(20, 18))
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='YlOrRd',
    xticklabels=class_names, 
    yticklabels=class_names,
    cbar_kws={'label': 'Count'}
)
plt.title('Confusion Matrix - Skin Disease Classification', fontsize=16, fontweight='bold', pad=20)
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('confusion_matrix_improved.png', dpi=300, bbox_inches='tight')
print("Confusion matrix saved as 'confusion_matrix_improved.png'")
plt.show()

# Per-class accuracy analysis
print("\n" + "="*70)
print("Per-Class Accuracy Analysis")
print("="*70)
class_accuracies = []
for i, class_name in enumerate(class_names):
    class_mask = true_classes == i
    if np.sum(class_mask) > 0:
        class_correct = np.sum(predicted_classes[class_mask] == i)
        class_total = np.sum(class_mask)
        class_acc = class_correct / class_total
        class_accuracies.append((class_name, class_acc, class_total))
        print(f"{class_name[:50]:50s}: {class_acc:6.2%} ({class_correct}/{class_total})")

# Save the final model
model.save('skin_disease_model_improved.h5')
print("\n" + "="*70)
print("Model saved as 'skin_disease_model_improved.h5'")
print("="*70)

# Also save the best model with a different name for backup
import shutil
if os.path.exists('best_skin_disease_model.h5'):
    shutil.copy('best_skin_disease_model.h5', 'skin_disease_model.h5')
    print("Best model also saved as 'skin_disease_model.h5' (for compatibility)")

# Function to predict with confidence analysis
def predict_skin_disease_advanced(img_path):
    """
    Predict skin disease with detailed confidence analysis
    """
    img = tf.keras.preprocessing.image.load_img(
        img_path, 
        target_size=(IMG_HEIGHT, IMG_WIDTH)
    )
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    img_array /= 255.0
    
    predictions = model.predict(img_array, verbose=0)
    
    # Get top 5 predictions
    top_5_idx = np.argsort(predictions[0])[-5:][::-1]
    
    print("\nTop 5 Predictions:")
    print("-" * 70)
    for i, idx in enumerate(top_5_idx, 1):
        print(f"{i}. {class_names[idx]:50s}: {predictions[0][idx]*100:6.2f}%")
    
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = np.max(predictions[0]) * 100
    
    return predicted_class, confidence

print("\n" + "="*70)
print("Training Complete!")
print("="*70)
print("\nKey Improvements Implemented:")
print("1. ✓ ResNet50V2 architecture (stable and powerful)")
print("2. ✓ Enhanced data augmentation")
print("3. ✓ Two-phase training (freeze + fine-tune)")
print("4. ✓ Class weight balancing")
print("5. ✓ Advanced regularization (Dropout, L2, BatchNorm)")
print("6. ✓ Multiple evaluation metrics")
print("7. ✓ Learning rate scheduling")
print("8. ✓ Model checkpointing")
print("9. ✓ TensorBoard logging")
print("10. ✓ Comprehensive evaluation")
print("\nUse predict_skin_disease_advanced() for detailed predictions")
print(f"View training progress: tensorboard --logdir={log_dir}")
print("="*70)