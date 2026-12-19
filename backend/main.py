
import json
import logging
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import numpy as np
import tensorflow as tf

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "efficientnetb0_clean.keras"
CLASS_PATH = MODEL_DIR / "class_indices_efficientnet.json"

MODEL_NAME = "EfficientNetB0"

IMAGE_SIZE = (224, 224)
MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png"
}

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

# These variables are populated when the API starts.
model = None
class_names = None


# --------------------------------------------------
# Model Loading
# --------------------------------------------------

def load_model_and_classes():
    global model, class_names

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not CLASS_PATH.is_file():
        raise FileNotFoundError(
            f"Class mapping file not found: {CLASS_PATH}"
        )

    logger.info("Loading %s model...", MODEL_NAME)

    loaded_model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        class_indices = json.load(file)

    if not isinstance(class_indices, dict):
        raise ValueError("Class mapping must be a JSON object.")

    loaded_class_names = {
        int(index): name
        for name, index in class_indices.items()
    }

    if set(loaded_class_names.keys()) != {0, 1}:
        raise ValueError(
            "The class mapping must contain exactly class indices 0 and 1."
        )

    if set(loaded_class_names.values()) != {
        "fractured",
        "not fractured"
    }:
        raise ValueError(
            "Unexpected class names in the EfficientNetB0 mapping."
        )

    if loaded_model.input_shape[-3:] != (224, 224, 3):
        raise ValueError(
            f"Unexpected model input shape: {loaded_model.input_shape}"
        )

    if loaded_model.output_shape[-1] != 1:
        raise ValueError(
            f"Expected one sigmoid output, got: {loaded_model.output_shape}"
        )

    model = loaded_model
    class_names = loaded_class_names

    logger.info("%s loaded successfully.", MODEL_NAME)
    logger.info("Class mapping: %s", class_names)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model_and_classes()
    yield


# --------------------------------------------------
# FastAPI Application
# --------------------------------------------------

app = FastAPI(
    title="Bone Fracture Classification API",
    description=(
        "Educational bone X-ray image classification "
        "using EfficientNetB0."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# CORS
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)


# --------------------------------------------------
# Image Processing
# --------------------------------------------------

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Validate, decode, resize and prepare an image
    for EfficientNetB0.

    EfficientNetB0 includes its own rescaling/
    preprocessing layers, so the image is passed
    as RGB pixel values in the 0-255 range.
    """

    try:
        # Verify that the uploaded file is a valid image.
        with Image.open(BytesIO(image_bytes)) as img:
            if img.format not in ("JPEG", "PNG"):
                raise HTTPException(
                    status_code=415,
                    detail="Only JPG, JPEG and PNG images are supported."
                )

            width, height = img.size

            if width <= 0 or height <= 0:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid image dimensions."
                )

            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=400,
                    detail="Image dimensions are too large."
                )

            img.verify()

        # Reopen after verify because verify() invalidates the image.
        with Image.open(BytesIO(image_bytes)) as img:
            img = img.convert("RGB")

            img = img.resize(
                IMAGE_SIZE,
                Image.Resampling.BILINEAR
            )

            image_array = np.asarray(
                img,
                dtype=np.float32
            )

        # Add batch dimension: (1, 224, 224, 3)
        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        return image_array

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ) as error:
        logger.warning("Invalid uploaded image: %s", error)

        raise HTTPException(
            status_code=400,
            detail="The uploaded image could not be read."
        )


# --------------------------------------------------
# Routes
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "success": True,
        "message": "Bone Fracture Classification API is running.",
        "model": MODEL_NAME
    }


@app.get("/health")
def health():
    return {
        "success": True,
        "status": "healthy" if model is not None else "not ready",
        "model": MODEL_NAME,
        "model_loaded": model is not None,
        "class_names": class_names
    }


# --------------------------------------------------
# Prediction Endpoint
# --------------------------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if model is None or class_names is None:
        raise HTTPException(
            status_code=503,
            detail="The classification model is not ready."
        )

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Only JPG, JPEG and PNG images are supported."
        )

    try:
        # Read at most 10 MB + 1 byte to enforce the limit.
        image_bytes = await file.read(MAX_FILE_SIZE + 1)

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty."
            )

        if len(image_bytes) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image size must not exceed 10 MB."
            )

        image_array = preprocess_image(image_bytes)

        # EfficientNetB0 performs its own input rescaling.
        prediction = model.predict(
            image_array,
            verbose=0
        )

        prediction = np.asarray(prediction).reshape(-1)

        if prediction.size != 1:
            raise ValueError(
                f"Unexpected prediction output shape: {prediction.shape}"
            )

        probability_class_1 = float(prediction[0])

        if not np.isfinite(probability_class_1):
            raise ValueError("Model returned an invalid prediction.")

        if not 0.0 <= probability_class_1 <= 1.0:
            raise ValueError("Model output is outside the expected range.")

        # The sigmoid output represents the probability
        # of class index 1.
        predicted_index = int(probability_class_1 >= 0.5)

        confidence = (
            probability_class_1
            if predicted_index == 1
            else 1.0 - probability_class_1
        )

        predicted_class = class_names[predicted_index]

        probabilities = {
            class_names[0]: round(
                (1.0 - probability_class_1) * 100,
                2
            ),
            class_names[1]: round(
                probability_class_1 * 100,
                2
            )
        }

        return {
            "success": True,
            "model": MODEL_NAME,
            "predicted_class": predicted_class,
            "class_index": predicted_index,
            "confidence": round(confidence * 100, 2),
            "probabilities": probabilities,
            "message": (
                "Educational image classification result. "
                "Not a medical diagnosis."
            )
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception(
            "Prediction failed using %s.",
            MODEL_NAME
        )

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the image."
        )

    finally:
        await file.close()
