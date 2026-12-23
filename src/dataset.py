import os
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class OCRDataset(Dataset):
    def __init__(self, csv_file, image_dir, char_to_idx=None):
        self.data = pd.read_csv(csv_file)
        self.image_dir = image_dir

        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        if char_to_idx is None:
            chars = sorted(set("".join(self.data["text"].astype(str))))
            self.char_to_idx = {c: i + 1 for i, c in enumerate(chars)}
        else:
            self.char_to_idx = char_to_idx

        self.idx_to_char = {v: k for k, v in self.char_to_idx.items()}

    def __len__(self):
        return len(self.data)

    def encode(self, text):
        return torch.tensor(
            [self.char_to_idx[c] for c in text],
            dtype=torch.long
        )

    def __getitem__(self, index):
        row = self.data.iloc[index]
        path = os.path.join(self.image_dir, str(row["filename"]))

        image = Image.open(path).convert("RGB")
        image = self.transform(image)

        text = str(row["text"])
        target = self.encode(text)

        return image, target, text


def collate_fn(batch):
    images = torch.stack([item[0] for item in batch])
    targets = torch.cat([item[1] for item in batch])

    target_lengths = torch.tensor(
        [len(item[1]) for item in batch],
        dtype=torch.long
    )

    texts = [item[2] for item in batch]

    return images, targets, target_lengths, texts
