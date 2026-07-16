import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from _04_cnn_model import create_cnn_model  # import model

# Load dataset
X = np.load("X.npy")
y = np.load("y.npy")

print("Dataset loaded:", X.shape, y.shape)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# DATA AUGMENTATION (NEW PART)
# ==============================
datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

datagen.fit(X_train)

# Create model
num_classes = len(np.unique(y))
model = create_cnn_model(num_classes=num_classes)

# ==============================
# TRAIN MODEL USING AUGMENTATION
# ==============================
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=8),
    epochs=15,
    validation_data=(X_test, y_test)
)

# Save model
model.save("models/cnn_face_model.h5")
print("Model saved!")

# Plot accuracy graph
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title("Training Accuracy")
plt.savefig("results/accuracy_graph.png")
plt.show()