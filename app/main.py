from pathlib import Path

import torch
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image
from torchvision import transforms

from src.model import CRNN
from src.utils import greedy_decode


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_FILE = BASE_DIR / "models" / "ocr_model.pth"

app = FastAPI(title="CRNN_Reader")

templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# Load trained model once when application starts
# --------------------------------------------------

checkpoint = torch.load(
    MODEL_FILE,
    map_location=device,
    weights_only=False,
)

char_to_idx = checkpoint["char_to_idx"]
idx_to_char = checkpoint["idx_to_char"]

model = CRNN(num_classes=len(char_to_idx) + 1)
model.load_state_dict(checkpoint["model_state"])
model.to(device)
model.eval()


# --------------------------------------------------
# Image preprocessing
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


# --------------------------------------------------
# Routes
# --------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context = {
            "prediction": None,
            "error": None,
        },
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...),
):
    try:
        # Basic file validation
        if not file.filename:
            raise ValueError("Please select an image.")

        allowed_types = {
            "image/png",
            "image/jpeg",
            "image/jpg",
            "image/webp",
        }

        if file.content_type not in allowed_types:
            raise ValueError(
                "Please upload a PNG, JPG, JPEG, or WEBP image."
            )

        # Read uploaded image
        image_data = await file.read()

        from io import BytesIO

        image = Image.open(BytesIO(image_data)).convert("RGB")

        # Preprocess
        image_tensor = transform(image)

        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0)

        image_tensor = image_tensor.to(device)

        # Prediction
        with torch.no_grad():
            logits = model(image_tensor)

        prediction = greedy_decode(
            logits,
            idx_to_char,
        )[0]

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context = {
                "prediction": prediction,
                "error": None,
            },
        )

    except Exception as exc:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context = {
                "prediction": None,
                "error": str(exc),
            },
        )