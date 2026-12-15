"""Serve the blend over HTTP and log every prediction for monitoring.

uvicorn serve:app --app-dir src --port 8008
curl -X POST localhost:8008/classify -H "content-type: application/json" -d '{"title": "Furnizim me goma dimërore"}'
"""
import json, time
from datetime import datetime, timezone

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field

from blended import Blend
from common import DATA, labels, text

LOG = DATA / 'served.jsonl'
names = labels()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = Blend(device)
app = FastAPI(title='Kosovo tender classifier')


class Tender(BaseModel):
    title: str = Field(min_length=3, max_length=500)
    buyer: str = ''


@app.get('/health')
def health():
    return {'ok': True, 'device': device, 'classes': len(names)}


@app.post('/classify')
def classify(t: Tender):
    t0 = time.perf_counter()
    p = model.probs([text({'title': t.title, 'buyer': t.buyer})])[0]
    out = [{'division': model.classes[i], 'name': names[model.classes[i]], 'confidence': round(float(p[i]), 3)}
           for i in (-p).argsort()[:3]]
    ms = round((time.perf_counter() - t0) * 1000, 1)
    with LOG.open('a', encoding='utf8') as f:
        f.write(json.dumps({'at': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'title': t.title,
                            'division': out[0]['division'], 'confidence': out[0]['confidence'], 'ms': ms},
                           ensure_ascii=False) + '\n')
    return {'best': out[0], 'top3': out, 'ms': ms, 'low_confidence': out[0]['confidence'] < 0.5}
