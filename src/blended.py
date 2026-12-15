"""The released model: a weighted average of the TF-IDF baseline and the fine-tuned XLM-R."""
import json

import joblib
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import ROOT, params

XLMR, BLEND = ROOT / 'models' / 'xlmr', ROOT / 'models' / 'blend'


class Xlmr:
    def __init__(self, device='cpu'):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(XLMR)
        self.net = AutoModelForSequenceClassification.from_pretrained(XLMR).to(device).eval()
        self.classes = [self.net.config.id2label[i] for i in range(self.net.config.num_labels)]
        self.max_len = params('train')['max_len']

    def probs(self, texts, batch=32):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                x = self.tok(texts[i:i + batch], return_tensors='pt', padding=True, truncation=True, max_length=self.max_len)
                out.append(self.net(**x.to(self.device)).logits.float().softmax(-1).cpu().numpy())
        return np.concatenate(out)


def tfidf_probs(model, texts, classes):
    """Baseline probabilities, with the columns in XLM-R's class order."""
    cols = list(model.classes_)
    return model.predict_proba(texts)[:, [cols.index(c) for c in classes]]


class Blend:
    def __init__(self, device='cpu'):
        self.xlmr = Xlmr(device)
        self.tfidf = joblib.load(BLEND / 'tfidf.joblib')
        self.weight = json.loads((BLEND / 'blend.json').read_text(encoding='utf8'))['xlmr_weight']
        self.classes = self.xlmr.classes

    def probs(self, texts):
        return self.weight * self.xlmr.probs(texts) + (1 - self.weight) * tfidf_probs(self.tfidf, texts, self.classes)
