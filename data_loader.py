"""
Data loading module for BERT Chinese News Classification.
Handles text-label parsing and label mapping from 1-10 to 0-9.
"""
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from config import Config


class NewsDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=64):
        self.texts = []
        self.labels = []
        self.tokenizer = tokenizer
        self.max_length = max_length

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Format: text[\t]label_id (tab as primary separator)
                if "\t" in line:
                    parts = line.rsplit("\t", 1)
                else:
                    parts = line.rsplit(" ", 1)
                if len(parts) != 2:
                    continue
                text, label_str = parts
                label = int(label_str)
                self.texts.append(text)
                self.labels.append(label)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long)
        }


def get_data_loaders(tokenizer):
    train_dataset = NewsDataset(Config.DATA_DIR / "train.txt", tokenizer, Config.MAX_LENGTH)
    dev_dataset = NewsDataset(Config.DATA_DIR / "dev.txt", tokenizer, Config.MAX_LENGTH)
    test_dataset = NewsDataset(Config.DATA_DIR / "test.txt", tokenizer, Config.MAX_LENGTH)

    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=Config.BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE)

    return train_loader, dev_loader, test_loader


def get_tokenizer():
    return BertTokenizer.from_pretrained(str(Config.MODEL_PATH))
