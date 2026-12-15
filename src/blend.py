"""Pick the blend weight on the validation set, then score the blend on the test set."""
import json

import joblib
import mlflow
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

from baseline import build
from blended import BLEND, Xlmr, tfidf_probs
from common import METRICS, labels, params, read, save_metrics, text

train, val, test = read('train'), read('val'), read('test')
X = lambda rows: [text(r) for r in rows]
y = lambda rows: np.array([r['division'] for r in rows])
xlmr = Xlmr()
classes = np.array(xlmr.classes)


def f1(gold, pred):
    return f1_score(gold, pred, average='macro', zero_division=0)


# 1. the weight: validation only, with a baseline that hasn't seen the validation rows
a, b = tfidf_probs(build().fit(X(train), y(train)), X(val), xlmr.classes), xlmr.probs(X(val))
by_weight = {w: round(f1(y(val), classes[(w * b + (1 - w) * a).argmax(1)]), 4) for w in params('blend')['weights']}
weight = max(by_weight, key=by_weight.get)
val_p = weight * b + (1 - weight) * a
val_conf, val_pred = val_p.max(1), classes[val_p.argmax(1)]
print('validation macro-F1 by XLM-R weight:', by_weight, '->', weight)

# 2. the released model: the baseline refitted on train + val, as in baseline.py
tfidf = build().fit(X(train + val), y(train + val))
BLEND.mkdir(parents=True, exist_ok=True)
joblib.dump(tfidf, BLEND / 'tfidf.joblib')
(BLEND / 'blend.json').write_text(json.dumps({'xlmr_weight': weight}), encoding='utf8')

# 3. the test set
gold = y(test)
base_p = tfidf_probs(tfidf, X(test), xlmr.classes)
p = weight * xlmr.probs(X(test)) + (1 - weight) * base_p
pred, base = classes[p.argmax(1)], classes[base_p.argmax(1)]
top3 = np.mean([g in classes[i] for g, i in zip(gold, np.argsort(-p, axis=1)[:, :3])])

# how sure is the gain? resample the test set 2,000 times
rng = np.random.default_rng(0)
gain = []
for _ in range(2000):
    i = rng.integers(0, len(gold), len(gold))
    gain.append([f1(gold[i], pred[i]) - f1(gold[i], base[i]), (pred[i] == gold[i]).mean() - (base[i] == gold[i]).mean()])
lo, hi = np.percentile(gain, [2.5, 97.5], axis=0).round(4)

m = {'model': f'blend ({weight} XLM-R + {round(1 - weight, 2)} TF-IDF)', 'accuracy': round(accuracy_score(gold, pred), 4),
     'macro_f1': round(f1(gold, pred), 4), 'top3_accuracy': round(float(top3), 4), 'test_rows': len(test),
     'gain_macro_f1_95ci': [float(lo[0]), float(hi[0])], 'gain_accuracy_95ci': [float(lo[1]), float(hi[1])],
     'val_macro_f1_by_weight': {str(k): v for k, v in by_weight.items()},
     'val_predicted_mix': {str(c): int((val_pred == c).sum()) for c in classes},  # what monitor.py calls normal
     'val_low_confidence_share': round(float((val_conf < 0.5).mean()), 4),
     'test_low_confidence_share': round(float((p.max(1) < 0.5).mean()), 4),
     'test_accuracy_when_confident': round(float((pred == gold)[p.max(1) >= 0.5].mean()), 4)}
mlflow.set_experiment('tender-classifier')
with mlflow.start_run(run_name='blend'):
    mlflow.log_params({'model': 'blend', 'xlmr_weight': weight})
    mlflow.log_metrics({k: v for k, v in m.items() if isinstance(v, (int, float))})
save_metrics('blend', m)
names = labels()
(METRICS / 'blend_report.txt').write_text(
    classification_report(gold, pred, labels=xlmr.classes, target_names=[f'{d} {names[d][:40]}' for d in xlmr.classes],
                          zero_division=0), encoding='utf8')
print(json.dumps(m, indent=2))
