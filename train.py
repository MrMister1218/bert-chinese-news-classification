"""
Training script for BERT Chinese News Classification.

- AdamW optimizer with weight decay
- Automatic Mixed Precision (AMP) for RTX 4080
- Early Stopping mechanism
- Saves best model, generates classification report, and plots curves.
"""
import random
import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import Config
from data_loader import get_data_loaders, get_tokenizer
from model import BertClassifier


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_epoch(model, loader, optimizer, scheduler, scaler, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training")
    for batch in pbar:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        # AMP: automatic mixed precision for RTX 4080
        with torch.amp.autocast("cuda"):
            outputs = model(input_ids, attention_mask, labels=labels)
            loss = outputs.loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        preds = outputs.logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{correct/total:.4f}"})

    return total_loss / len(loader), correct / total


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            with torch.amp.autocast("cuda"):
                outputs = model(input_ids, attention_mask, labels=labels)

            total_loss += outputs.loss.item()
            preds = outputs.logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return total_loss / len(loader), correct / total, all_preds, all_labels


def plot_metrics(train_losses, train_accs, dev_losses, dev_accs, save_path):
    epochs = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_losses, "b-", label="Train Loss")
    ax1.plot(epochs, dev_losses, "r-", label="Dev Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs, train_accs, "b-", label="Train Acc")
    ax2.plot(epochs, dev_accs, "r-", label="Dev Acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy Curve")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Metrics plot saved to {save_path}")


def plot_confusion_matrix(test_labels, test_preds, save_path):
    cm = confusion_matrix(test_labels, test_preds)
    label_names = ["金融", "房产", "经济", "教育", "科技", "社会", "国际", "体育", "游戏", "娱乐"]

    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(Config.NUM_CLASSES))
    ax.set_yticks(range(Config.NUM_CLASSES))
    ax.set_xticklabels(label_names, fontsize=9)
    ax.set_yticklabels(label_names, fontsize=9)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title("Confusion Matrix", fontsize=13)

    for i in range(Config.NUM_CLASSES):
        for j in range(Config.NUM_CLASSES):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=8)

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def main():
    set_seed(Config.SEED)

    # Device detection: prioritize CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = get_tokenizer()
    train_loader, dev_loader, test_loader = get_data_loaders(tokenizer)

    model = BertClassifier(num_classes=Config.NUM_CLASSES).to(device)
    print(f"Model loaded with {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")

    # AdamW optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY
    )
    total_steps = len(train_loader) * Config.EPOCHS
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.0, total_iters=total_steps
    )

    # AMP GradScaler for RTX 4080
    scaler = torch.amp.GradScaler("cuda")

    best_dev_acc = 0.0
    patience_counter = 0
    train_losses, train_accs = [], []
    dev_losses, dev_accs = [], []

    for epoch in range(1, Config.EPOCHS + 1):
        print(f"\n{'='*40}")
        print(f"Epoch {epoch}/{Config.EPOCHS}")
        print(f"{'='*40}")

        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, scaler, device)
        dev_loss, dev_acc, _, _ = evaluate(model, dev_loader, device)

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        dev_losses.append(dev_loss)
        dev_accs.append(dev_acc)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Dev Loss:   {dev_loss:.4f} | Dev Acc:   {dev_acc:.4f}")

        # Early Stopping
        if dev_acc > best_dev_acc:
            best_dev_acc = dev_acc
            patience_counter = 0
            torch.save(model.state_dict(), Config.BEST_MODEL_PATH)
            print(f"*** Best model saved (dev_acc={dev_acc:.4f}) ***")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{Config.PATIENCE}")
            if patience_counter >= Config.PATIENCE:
                print("Early stopping triggered.")
                break

    # Plot curves
    plot_metrics(train_losses, train_accs, dev_losses, dev_accs, Config.OUTPUT_DIR / "metrics.png")

    # Load best model and evaluate on test set
    model.load_state_dict(torch.load(Config.BEST_MODEL_PATH, weights_only=True))
    test_loss, test_acc, test_preds, test_labels = evaluate(model, test_loader, device)
    print(f"\nTest Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")

    # Classification report (labels 0-9 mapped back to 1-10 for readability)
    target_names = [f"Class {i+1}" for i in range(Config.NUM_CLASSES)]
    report = classification_report(
        test_labels, test_preds,
        target_names=target_names,
        labels=list(range(Config.NUM_CLASSES)),
        digits=4
    )
    print("\nClassification Report:")
    print(report)

    with open(Config.OUTPUT_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Classification report saved to {Config.OUTPUT_DIR / 'classification_report.txt'}")

    # Confusion matrix
    plot_confusion_matrix(test_labels, test_preds, Config.OUTPUT_DIR / "confusion_matrix.png")


if __name__ == "__main__":
    main()
