import os
import random
import torch
from torch.nn import CTCLoss
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from dataset import OCRDataset, collate_fn
from model import CRNN
from utils import greedy_decode, exact_accuracy


CSV_FILE = "data/labels.csv"
IMAGE_DIR = "data/images"
MODEL_FILE = "models/ocr_model.pth"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 1e-3
SEED = 42


def evaluate(model, loader, device, idx_to_char):
    model.eval()
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for images, _, _, texts in loader:
            images = images.to(device)
            logits = model(images)
            predictions = greedy_decode(logits, idx_to_char)

            all_predictions.extend(predictions)
            all_targets.extend(texts)

    return exact_accuracy(all_predictions, all_targets)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    dataset = OCRDataset(CSV_FILE, IMAGE_DIR)

    if len(dataset) < 20:
        raise ValueError("Use at least 20 labeled images for a meaningful pipeline test.")

    train_size = max(1, int(0.9 * len(dataset)))
    val_size = len(dataset) - train_size

    train_set, val_set = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn
    )

    num_classes = len(dataset.char_to_idx) + 1
    model = CRNN(num_classes).to(device)

    criterion = CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_accuracy = -1.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

        for images, targets, target_lengths, _ in bar:
            images = images.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            optimizer.zero_grad()

            logits = model(images)  # [B, T, C]
            log_probs = logits.log_softmax(2).permute(1, 0, 2)

            input_lengths = torch.full(
                (images.size(0),),
                log_probs.size(0),
                dtype=torch.long,
                device=device
            )

            loss = criterion(
                log_probs,
                targets,
                input_lengths,
                target_lengths
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item()
            bar.set_postfix(loss=f"{loss.item():.4f}")

        val_acc = evaluate(
            model,
            val_loader,
            device,
            dataset.idx_to_char
        )

        avg_loss = total_loss / max(1, len(train_loader))

        print(
            f"Epoch {epoch}: "
            f"train_loss={avg_loss:.4f} "
            f"val_exact_accuracy={val_acc:.4f}"
        )

        if val_acc > best_accuracy:
            best_accuracy = val_acc

            os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "char_to_idx": dataset.char_to_idx,
                    "idx_to_char": dataset.idx_to_char,
                },
                MODEL_FILE
            )

            print("Saved best model.")

    print("Training complete.")
    print("Best validation exact accuracy:", best_accuracy)


if __name__ == "__main__":
    main()
