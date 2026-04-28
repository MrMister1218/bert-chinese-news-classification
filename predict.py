"""
Single-text inference script for BERT Chinese News Classification.
Loads trained weights and outputs predicted class (mapped back to 1-10) with label name.
"""
import torch
from transformers import BertTokenizer
from model import BertClassifier
from config import Config

LABEL_NAMES = ["金融", "房产", "经济", "教育", "科技", "社会", "国际", "体育", "游戏", "娱乐"]


def predict(text, model, tokenizer, device):
    model.eval()
    encoding = tokenizer(
        text,
        max_length=Config.MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        with torch.amp.autocast("cuda"):
            outputs = model(input_ids, attention_mask)

    pred = outputs.logits.argmax(dim=-1).item()
    return pred, LABEL_NAMES[pred]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = BertTokenizer.from_pretrained(str(Config.MODEL_PATH))
    model = BertClassifier(num_classes=Config.NUM_CLASSES).to(device)

    model.load_state_dict(torch.load(Config.BEST_MODEL_PATH, weights_only=True))
    print("Model weights loaded successfully.")

    print("\n" + "=" * 60)
    print("BERT 中文新闻分类器")
    print("标签: 0金融 1房产 2经济 3教育 4科技 5社会 6国际 7体育 8游戏 9娱乐")
    print("=" * 60)

    while True:
        try:
            text = input("\n请输入新闻标题: ").strip()
            if text.lower() in ("quit", "exit", "q"):
                print("退出。")
                break
            if not text:
                continue
            label, name = predict(text, model, tokenizer, device)
            print(f"预测类别: {label} — {name}")
        except KeyboardInterrupt:
            print("\n退出。")
            break


if __name__ == "__main__":
    main()
