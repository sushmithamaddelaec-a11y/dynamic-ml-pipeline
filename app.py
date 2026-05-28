from fastapi import FastAPI, UploadFile, File
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

import numpy as np
from PIL import Image
import io

app = FastAPI()

model = load_model("model.h5")

class_names = ["Class1", "Class2"]

@app.get("/")
def home():
    return {
        "message": "Dynamic ML API Running"
    }

@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):

    contents = await file.read()

    img = Image.open(
        io.BytesIO(contents)
    ).convert("RGB")

    img = img.resize((224,224))

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = img_array / 255.0

    prediction = model.predict(img_array)

    predicted_class = class_names[
        np.argmax(prediction)
    ]

    confidence = float(
        np.max(prediction)
    )

    return {
        "prediction": predicted_class,
        "confidence": confidence
    }