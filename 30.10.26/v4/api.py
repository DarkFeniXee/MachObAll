import zipfile
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, UploadFile
from PIL import Image, ImageOps

with zipfile.ZipFile("../v3/WeatherV2.tflite", "r") as zf:
    classes = zf.read("labels.txt").decode("utf-8").splitlines()

interpreter = tf.lite.Interpreter(model_path="../v3/WeatherV2.tflite")
interpreter.allocate_tensors()

app = FastAPI()


@app.post("/predict")
def predict(file: UploadFile):
    with Image.open(file.file) as img:
        img = ImageOps.fit(img.convert("RGB"), (224, 224), Image.Resampling.LANCZOS)
        x = np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)

    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], x)
    interpreter.invoke()
    probs = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0]

    ranked = sorted(zip(classes, probs), key=lambda item: item[1], reverse=True)
    return [{cls: round(float(prob) * 100, 2)} for cls, prob in ranked]