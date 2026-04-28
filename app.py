"""
Flask API server for BERT Chinese News Classification predictions.
"""
import torch
from flask import Flask, render_template, request, jsonify
from transformers import BertTokenizer
from model import BertClassifier
from config import Config

app = Flask(__name__)

LABEL_NAMES = ["金融", "房产", "经济", "教育", "科技", "社会", "国际", "体育", "游戏", "娱乐"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizer.from_pretrained(str(Config.MODEL_PATH))
model = BertClassifier(num_classes=Config.NUM_CLASSES).to(device)
model.load_state_dict(torch.load(Config.BEST_MODEL_PATH, weights_only=True))
model.eval()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "请输入新闻标题"}), 400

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

    probs = torch.softmax(outputs.logits, dim=-1)
    pred = probs.argmax(dim=-1).item()
    confidence = probs[0][pred].item()

    result = {
        "label": pred,
        "label_name": LABEL_NAMES[pred],
        "confidence": round(confidence * 100, 2),
        "all": {LABEL_NAMES[i]: round(probs[0][i].item() * 100, 2) for i in range(10)}
    }
    return jsonify(result)


if __name__ == "__main__":
    print(f"Device: {device}")
    app.run(host="0.0.0.0", port=5000, debug=False)
