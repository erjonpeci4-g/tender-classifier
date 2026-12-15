"""TF-IDF + logistic regression: the cheap baseline every fine-tune has to beat."""
import time

import mlflow
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline, make_union

from common import params, read, save_metrics, text

p = params('baseline')


def build():
    return make_pipeline(
        make_union(TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True, max_features=p['max_features']),
                   TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        LogisticRegression(C=p['C'], max_iter=3000))


if __name__ == '__main__':
    train, test = read('train') + read('val'), read('test')
    model = build()
    mlflow.set_experiment('tender-classifier')
    with mlflow.start_run(run_name='tfidf-logreg'):
        mlflow.log_params({'model': 'tfidf-logreg', **p, 'train_rows': len(train)})
        t0 = time.time()
        model.fit([text(r) for r in train], [r['division'] for r in train])
        fit_s = time.time() - t0
        t0 = time.perf_counter()
        pred = model.predict([text(r) for r in test])
        ms = (time.perf_counter() - t0) / len(test) * 1000
        gold = [r['division'] for r in test]
        m = {'model': 'TF-IDF + logistic regression', 'accuracy': round(accuracy_score(gold, pred), 4),
             'macro_f1': round(f1_score(gold, pred, average='macro'), 4), 'ms_per_tender': round(ms, 3),
             'train_seconds': round(fit_s, 1), 'test_rows': len(test), 'cost_per_1000_usd': 0}
        mlflow.log_metrics({k: v for k, v in m.items() if isinstance(v, (int, float))})
    save_metrics('baseline', m)
    print(m)
