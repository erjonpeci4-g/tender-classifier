"""Zero-shot: ask a general local LLM (gemma3:4b in Ollama) to pick the CPV division. No training."""
import json, random, time

import mlflow
import requests
from sklearn.metrics import accuracy_score, f1_score

from common import labels, params, read, save_metrics, text

p = params('llm')
names = labels()
menu = '\n'.join(f'{d}: {n}' for d, n in names.items())
SYSTEM = ('You sort Kosovo public tenders into CPV divisions. Reply with JSON {"division": "<two digits>"}, '
          'choosing exactly one code from this list:\n' + menu)
SCHEMA = {'type': 'object', 'required': ['division'], 'properties': {'division': {'type': 'string', 'enum': list(names)}}}


def ask(t):
    for i in range(3):
        try:
            r = requests.post('http://localhost:11434/api/chat', timeout=300, json={
                'model': p['model'], 'stream': False, 'format': SCHEMA, 'options': {'temperature': 0},
                'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': f'Tender: {t}'}]})
            r.raise_for_status()
            return json.loads(r.json()['message']['content'])['division']
        except (requests.RequestException, KeyError, ValueError):
            time.sleep(5)
    return None


if __name__ == '__main__':
    test = read('test')
    random.Random(0).shuffle(test)
    test = test[:p['sample']]
    mlflow.set_experiment('tender-classifier')
    with mlflow.start_run(run_name=f'zero-shot-{p["model"]}'):
        mlflow.log_params({'model': p['model'], 'sample': len(test)})
        ask(text(test[0]))  # load the model first
        t0 = time.perf_counter()
        pred = [ask(text(r)) for r in test]
        ms = (time.perf_counter() - t0) / len(test) * 1000
        gold = [r['division'] for r in test]
        pred = [x or '??' for x in pred]
        m = {'model': f'{p["model"]} (zero-shot, local)', 'accuracy': round(accuracy_score(gold, pred), 4),
             'macro_f1': round(f1_score(gold, pred, average='macro', labels=list(names)), 4),
             'ms_per_tender': round(ms, 1), 'test_rows': len(test), 'cost_per_1000_usd': 0}
        mlflow.log_metrics({k: v for k, v in m.items() if isinstance(v, (int, float))})
    save_metrics('llm', m)
    print(m)
