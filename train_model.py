import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import os

# Check if dataset exists
if not os.path.exists("chest_xray/train"):
    print("❌ Dataset not found. Please make sure 'chest_xray' folder is in this directory.")
    exit()

# Load and preprocess data
train_gen = ImageDataGenerator(rescale=1./255)
val_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    "chest_xray/train", target_size=(150, 150), batch_size=16, class_mode='binary'
)
val_data = val_gen.flow_from_directory(
    "chest_xray/val", target_size=(150, 150), batch_size=16, class_mode='binary'
)

# Build CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3), name="conv2d"),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

# Compile and train model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(train_data, epochs=5, validation_data=val_data)

# Save the trained model
model.save("pneumonia_model.h5")
print("✅ Training complete! Model saved as pneumonia_model.h5")
