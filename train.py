import json
import importlib

from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Load config
with open("config.json") as f:
    config = json.load(f)

dataset_path = config["dataset_path"]
model_name = config["model_name"]
epochs = config["epochs"]
img_size = config["img_size"]

# Dataset loader
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_size, img_size),
    batch_size=4,
    class_mode="categorical",
    subset="training"
)

val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_size, img_size),
    batch_size=4,
    class_mode="categorical",
    subset="validation"
)

# Dynamic model loading
module = importlib.import_module(
    f"models.{model_name}"
)

model = module.build_model(
    train_data.num_classes
)

# Compile
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Train
model.fit(
    train_data,
    validation_data=val_data,
    epochs=epochs
)

# Test
loss, accuracy = model.evaluate(val_data)

print("Accuracy:", accuracy)

# Save model
model.save("model.h5")

print("Training Completed")