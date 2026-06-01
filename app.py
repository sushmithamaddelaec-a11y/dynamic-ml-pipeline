import gradio as gr
import zipfile
import os
import shutil
import importlib.util

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

import numpy as np
from PIL import Image

os.makedirs("uploads", exist_ok=True)
os.makedirs("trained_models", exist_ok=True)


def train_model(dataset_zip, model_file):

    dataset_folder = "uploads/dataset"

    if os.path.exists(dataset_folder):
        shutil.rmtree(dataset_folder)

    os.makedirs(dataset_folder)

    with zipfile.ZipFile(dataset_zip.name, 'r') as zip_ref:
        zip_ref.extractall(dataset_folder)

    model_path = "uploads/user_model.py"

    shutil.copy(
        model_file.name,
        model_path
    )

    spec = importlib.util.spec_from_file_location(
        "user_model",
        model_path
    )

    user_model = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(user_model)

    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )

    train_data = datagen.flow_from_directory(
        dataset_folder,
        target_size=(224,224),
        batch_size=8,
        class_mode="categorical",
        subset="training"
    )

    val_data = datagen.flow_from_directory(
        dataset_folder,
        target_size=(224,224),
        batch_size=8,
        class_mode="categorical",
        subset="validation"
    )

    model = user_model.build_model(
        train_data.num_classes
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=3
    )

    acc = history.history["accuracy"][-1]

    model.save(
        "trained_models/model.h5"
    )

    return f"Training Complete. Accuracy = {acc:.4f}"


def predict_image(img):

    model = load_model(
        "trained_models/model.h5"
    )

    img = img.resize((224,224))

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = img_array / 255.0

    prediction = model.predict(img_array)

    return str(np.argmax(prediction))


with gr.Blocks() as demo:

    gr.Markdown("# Dynamic ML Pipeline")

    dataset = gr.File(
        label="Upload Dataset ZIP"
    )

    model_file = gr.File(
        label="Upload Model Python File"
    )

    train_btn = gr.Button(
        "Train Model"
    )

    train_output = gr.Textbox()

    train_btn.click(
        train_model,
        inputs=[
            dataset,
            model_file
        ],
        outputs=train_output
    )

    gr.Markdown("## Prediction")

    image_input = gr.Image(
        type="pil"
    )

    predict_btn = gr.Button(
        "Predict"
    )

    prediction_output = gr.Textbox()

    predict_btn.click(
        predict_image,
        inputs=image_input,
        outputs=prediction_output
    )

demo.launch(
    server_name="0.0.0.0",
    server_port=7860
)