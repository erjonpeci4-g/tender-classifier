"""All models on the same 500 test tenders the LLM was scored on, and CPU speed for the trained ones."""
import json, random, time

from sklearn.metrics import accuracy_score, f1_score

from blended import Blend, tfidf_probs
from common import METRICS, params, read, save_metrics, text

rows = read('test')
random.Random(0).shuffle(rows)  # the same 500 as llm_eval.py
rows = rows[:params('llm')['sample']]
texts, gold = [text(r) for r in rows], [r['division'] for r in rows]
blend = Blend()
classes = blend.classes


def score(probs, sample=200):
    pred = [classes[i] for i in probs(texts).argmax(1)]
    t0 = time.perf_counter()
    for t in texts[:sample]:  # one tender at a time, as the API sees them
        probs([t])
    return {'accuracy': round(accuracy_score(gold, pred), 4),
            'macro_f1': round(f1_score(gold, pred, average='macro', labels=classes, zero_division=0), 4),
            'cpu_ms': round((time.perf_counter() - t0) / sample * 1000, 2)}


llm = json.loads((METRICS / 'llm.json').read_text(encoding='utf8'))
out = {'rows': len(rows), 'baseline': score(lambda t: tfidf_probs(blend.tfidf, t, classes)), 'xlmr': score(blend.xlmr.probs),
       'blend': score(blend.probs), 'llm': {'accuracy': llm['accuracy'], 'macro_f1': llm['macro_f1']}}
save_metrics('compare', out)
print(json.dumps(out, indent=2))
