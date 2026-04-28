"""
BERT-based classifier for Chinese news classification.

Note on Bias:
Pre-trained BERT models encode societal biases present in their training data
(e.g., gender, nationality, political biases in Chinese text corpora).
Fine-tuning on a task-specific dataset helps the model adapt its representations
toward the target domain, reducing the influence of irrelevant biases from the
pre-trained weights and improving task-relevant performance.
"""
import torch
import torch.nn as nn
from transformers import BertForSequenceClassification, BertConfig
from config import Config


class BertClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super(BertClassifier, self).__init__()
        # Load pre-trained BERT model with classification head
        # google-bert/bert-base-chinese was trained on Chinese text, so it should
        # be used with Chinese tokenization. If this model were a general English
        # BERT, it would encode English-centric biases (e.g., regarding gender roles,
        # cultural assumptions) that fine-tuning on Chinese data would mitigate.
        self.bert = BertForSequenceClassification.from_pretrained(
            str(Config.MODEL_PATH),
            num_labels=num_classes
        )

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        return outputs  
