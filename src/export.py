"""Train the app's model on titles alone, write it as plain files, and check they give the same answers.

Same TF-IDF settings as the baseline, but without the buyer, because that is all the app gets. On the validation set
this beat the baseline trained with buyers, so it was picked there and scored once on the test set.

python src/export.py        # after dvc repro; writes app/model/ (not in git) and metrics/app.json
"""
import json, re, sys

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from baseline import build
from common import ROOT, read, save_metrics

sys.path.insert(0, str(ROOT / 'app'))
from model import Model  # noqa: E402

OUT = ROOT / 'app' / 'model'

title = lambda rows: [r['title'].strip() for r in rows]
train, test = read('train') + read('val'), read('test')
tfidf = build().fit(title(train), [r['division'] for r in train])
(_, chars), (_, words) = tfidf[0].transformer_list
weights, classes = tfidf[1].coef_.T, list(tfidf[1].classes_)

vocabulary, keep = [], []
for v, start in (chars, 0), (words, len(chars.vocabulary_)):
    # long numbers are reference numbers from single notices: no use for a new title, so they stay out of the download
    parts = [(p, i + start) for p, i in sorted(v.vocabulary_.items(), key=lambda x: x[1]) if not re.search(r'\d{6}', p)]
    vocabulary.append([p for p, _ in parts])
    keep += [i for _, i in parts]
idf = np.concatenate([chars.idf_, words.idf_])[keep]
scale = float(abs(weights).max() / 32767)

OUT.mkdir(exist_ok=True)
(OUT / 'vocabulary.json').write_text(json.dumps(vocabulary, ensure_ascii=False), encoding='utf8')
idf.astype('<f4').tofile(OUT / 'idf.bin')
np.round(weights[keep] / scale).astype('<i2').tofile(OUT / 'weights.bin')
(OUT / 'info.json').write_text(json.dumps({'classes': classes, 'scale': scale,
                                           'bias': tfidf[1].intercept_.tolist()}), encoding='utf8')

model = Model()
gold = np.array([r['division'] for r in test])
want, p = tfidf.predict_proba(title(test)), np.array([model.probs(r['title']) for r in test])
same = float((want.argmax(1) == p.argmax(1)).mean())
print(f'same answer on {same:.2%} of the test tenders, largest difference {abs(want - p).max():.4f}')
if same < 0.998:
    sys.exit('FAIL: the exported model does not match the original')

pred, sure = np.array(classes)[p.argmax(1)], p.max(1) >= 0.5
top3 = np.mean([g in np.array(classes)[np.argsort(-q)[:3]] for g, q in zip(gold, p)])
m = {'model': 'TF-IDF + logistic regression, titles only', 'test_rows': len(test),
     'same_answer_as_original': round(same, 4), 'accuracy': round(accuracy_score(gold, pred), 4),
     'macro_f1': round(f1_score(gold, pred, average='macro'), 4), 'top3_accuracy': round(float(top3), 4),
     'sure_share': round(float(sure.mean()), 4), 'accuracy_when_sure': round(float((pred == gold)[sure].mean()), 4)}
save_metrics('app', m)
print(json.dumps(m, indent=2))
