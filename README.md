# BERT-Based Chinese News Headline Classification

Fine-tuning `google-bert/bert-base-chinese` on a 10-class Chinese news headline dataset. Test accuracy: **94.57%**.

---

## File Descriptions

| File | Description |
|------|-------------|
| `config.py` | Configuration class — model path, max_length, batch_size, learning_rate, epochs, etc. |
| `data_loader.py` | PyTorch `Dataset` and `DataLoader` — loads tab-separated data, tokenizes with BERT tokenizer, supports train/dev/test splits. |
| `model.py` | `BertClassifier` — wraps `BertForSequenceClassification` with a 10-class classification head. |
| `train.py` | Training loop — AdamW optimizer, AMP for RTX 4080, Early Stopping, generates metrics curves, confusion matrix, and classification report. |
| `predict.py` | Single-text inference script — loads best weights, outputs predicted class (0–9) with label name. |
| `app.py` | Flask web server — serves a dark-themed UI for real-time news headline classification. |
| `templates/index.html` | Frontend HTML/CSS/JS — cyberpunk dark theme, confidence bar, per-class probability display. |

---

## Setup

```bash
conda activate py310
pip install torch transformers scikit-learn matplotlib tqdm flask
```

---

## Training

```bash
conda activate py310
$env:KMP_DUPLICATE_LIB_OK="TRUE"; python train.py
```

- Loads `google-bert/bert-base-chinese` from `models/bert-base-chinese/` (auto-downloads from HuggingFace if not found locally)
- Trains on 180K samples, validates on 10K
- Saves best model to `outputs/best_model.pt`
- Generates `outputs/metrics.png`, `outputs/confusion_matrix.png`, `outputs/classification_report.txt`

---

## Inference (CLI)

```bash
python predict.py
```

Enter a Chinese news headline to get the predicted class.

---

## Web Prediction Platform

```bash
$env:KMP_DUPLICATE_LIB_OK="TRUE"; python app.py
```

Open [http://localhost:5000](http://localhost:5000) in a browser.

---

## Output Files

| File | Description |
|------|-------------|
| `outputs/best_model.pt` | Best model weights (by dev accuracy) |
| `outputs/metrics.png` | Loss & Accuracy curves |
| `outputs/confusion_matrix.png` | 10×10 confusion matrix |
| `outputs/classification_report.txt` | Precision, Recall, F1 per class |
