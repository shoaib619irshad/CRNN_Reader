import sys
import torch
from PIL import Image
from torchvision import transforms

from model import CRNN
from utils import greedy_decode


MODEL_FILE = "models/ocr_model.pth"

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


def predict(image_path):
    checkpoint = torch.load(
        MODEL_FILE,
        map_location="cpu"
    )

    char_to_idx = checkpoint["char_to_idx"]
    idx_to_char = checkpoint["idx_to_char"]

    model = CRNN(len(char_to_idx) + 1)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        logits = model(image)

    result = greedy_decode(
        logits,
        idx_to_char
    )[0]

    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/predict.py path/to/image.png")
        raise SystemExit(1)

    print(predict(sys.argv[1]))
