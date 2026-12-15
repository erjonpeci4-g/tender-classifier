"""Fine-tune XLM-RoBERTa (a multilingual encoder that knows Albanian) to classify tenders by CPV division."""
import json, time

import mlflow
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer,
                          TrainingArguments, set_seed)
from datasets import Dataset

from common import ROOT, labels, params, read, save_metrics, text

p = params('train')
set_seed(p['seed'])
names = labels()
ids = {d: i for i, d in enumerate(names)}
tok = AutoTokenizer.from_pretrained(p['base_model'])


def ds(rows):
    d = Dataset.from_dict({'text': [text(r) for r in rows], 'label': [ids[r['division']] for r in rows]})
    return d.map(lambda b: tok(b['text'], truncation=True, max_length=p['max_len']), batched=True, remove_columns=['text'])


train, val, test = read('train'), read('val'), read('test')
model = AutoModelForSequenceClassification.from_pretrained(
    p['base_model'], num_labels=len(ids), id2label={i: d for d, i in ids.items()}, label2id=ids)


def scores(ev):
    pred = np.argmax(ev.predictions, axis=-1)
    return {'accuracy': accuracy_score(ev.label_ids, pred), 'macro_f1': f1_score(ev.label_ids, pred, average='macro')}


out = ROOT / 'models' / 'xlmr'
args = TrainingArguments(output_dir=str(ROOT / 'models' / 'checkpoints'), per_device_train_batch_size=p['batch'],
                         per_device_eval_batch_size=128, learning_rate=p['lr'], num_train_epochs=p['epochs'],
                         warmup_steps=0.06, weight_decay=0.01, fp16=torch.cuda.is_available(),
                         eval_strategy='epoch', save_strategy='epoch', save_total_limit=1,
                         load_best_model_at_end=True, metric_for_best_model='macro_f1',
                         logging_steps=50, report_to=[], seed=p['seed'])

mlflow.set_experiment('tender-classifier')
with mlflow.start_run(run_name='xlmr-finetune'):
    mlflow.log_params({'model': 'xlm-roberta-base', **p, 'train_rows': len(train), 'classes': len(ids)})
    trainer = Trainer(model=model, args=args, train_dataset=ds(train), eval_dataset=ds(val),
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=scores)
    t0 = time.time()
    trainer.train()
    train_s = time.time() - t0
    for h in trainer.state.log_history:
        if 'eval_macro_f1' in h:
            mlflow.log_metrics({'val_accuracy': h['eval_accuracy'], 'val_macro_f1': h['eval_macro_f1']}, step=int(h['epoch']))
        elif 'loss' in h:
            mlflow.log_metric('train_loss', h['loss'], step=h['step'])

    pred = np.argmax(trainer.predict(ds(test)).predictions, axis=-1)
    gold = [ids[r['division']] for r in test]
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))

    # speed: one tender at a time, as a live API would see them
    model = trainer.model.eval()
    sample = [text(r) for r in test[:200]]
    with torch.no_grad():
        model(**tok(sample[:5], return_tensors='pt', padding=True).to(model.device))
        t0 = time.perf_counter()
        for s in sample:
            model(**tok(s, return_tensors='pt', truncation=True, max_length=p['max_len']).to(model.device))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / len(sample) * 1000

    m = {'model': 'XLM-RoBERTa base, fine-tuned', 'accuracy': round(accuracy_score(gold, pred), 4),
         'macro_f1': round(f1_score(gold, pred, average='macro'), 4), 'ms_per_tender': round(ms, 2),
         'train_seconds': round(train_s), 'test_rows': len(test), 'cost_per_1000_usd': 0}
    mlflow.log_metrics({k: v for k, v in m.items() if isinstance(v, (int, float))})
    report = classification_report(gold, pred, labels=list(range(len(ids))),
                                   target_names=[f'{d} {names[d][:40]}' for d in ids], zero_division=0)
    mlflow.log_text(report, 'test_report.txt')
save_metrics('xlmr', m)
(ROOT / 'metrics' / 'xlmr_report.txt').write_text(report, encoding='utf8')
print(m)
print(report)
