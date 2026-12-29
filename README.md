# Kosovo tender classifier

A small model that reads the title of a Kosovo public tender, in Albanian, and says what is being bought: construction, medical supplies, IT services and so on (25 categories). It runs on a laptop CPU.

## Why

Every tender on e-Prokurimi has a CPV code, the EU's standard list of what is being bought. Companies use it to find tenders in their field. This project predicts the first two digits of that code (the "division") from the title and the buyer, and compares three ways of doing it: a classic text model, a fine-tuned multilingual model, and a general 4B LLM with no training.

## Results

Trained on tenders from 2019 to 2024 and tested on 1,238 newer ones (January 2025 to March 2026). Macro-F1 counts every category equally, so rare ones matter as much as construction.

| | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + logistic regression (baseline) | 65.5% | 0.595 |
| XLM-RoBERTa base, fine-tuned | 65.9% | 0.592 |
| **Blend of the two (released)** | **67.5%** | **0.609** |

The right category is in the blend's top three 88% of the time. When it is at least 50% sure (70% of tenders), it is right 80% of the time.

The LLM is slow, so it was scored on a random 500 of those tenders. All models on the same 500:

| | Accuracy | Macro-F1 | Time per tender, CPU |
|---|---|---|---|
| gemma3:4b, zero-shot | 47.6% | 0.321 | not measured fairly |
| Baseline | 63.6% | 0.560 | 2 ms |
| XLM-RoBERTa | 64.6% | 0.567 | 104 ms |
| **Blend** | **66.0%** | **0.589** | **79 ms** |

Times are rough: the laptop was doing other work, which is why the blend looks faster than the XLM-RoBERTa inside it. For the same reason, the LLM time stored in `metrics/llm.json` is not a fair speed figure.

### What to make of it

- **Fine-tuning alone did not beat the baseline.** A classic method that trains in a minute matched a model that took an hour on a GPU.
- **The two make different mistakes, so averaging them helps.** The accuracy gain over the baseline is 2.0 points (95% interval 0.3 to 3.6). The macro-F1 gain is 0.014, and its interval (-0.010 to 0.038) includes zero, so that part could be luck.
- **The release rule was changed.** I first set a target of 0.70 macro-F1, before seeing any results. No model reached it. The rule is now "the blend must beat the baseline on both scores".
- **The test set was looked at more than once.** A first 5-epoch model scored 0.450 on it and was clearly undertrained. The longer training and the blend weight were both chosen on validation data, but the decision to try a blend came after seeing the two models tie on the test set.
- **The labels are noisy.** In the training data, tenders with identical titles get the same category only about 78% of the time (183 tenders with a repeated title), which probably limits how high any model can score.

## How it works

```
open procurement data ──> 12,000 tenders ──> CPV code from each notice page
                                                   │
                      clean, remove duplicates, split by date   (DVC)
                                                   │
               ┌───────────────────────────────────┼──────────────────┐
      TF-IDF + logistic regression     XLM-RoBERTa fine-tune    gemma3:4b, zero-shot
               └───────── 0.7 ──── blend ──── 0.3 ─┘                  │
                                     │                        comparison only
                    test metrics ──> release gate (CI)
                                     │
                     FastAPI service ──> prediction log ──> drift monitor
```

- **Labels** come from the official notice pages, not from an LLM.
- **DVC** runs the steps and records which data, code and settings made each result. **MLflow** logs every run.
- **Split by date**: the model is tested on tenders newer than anything it trained on, as in real use.

## The app

```
python app/start.py
```

It opens a page, in English or Albanian, where you paste tender titles. Each one lands in its category on a board, and the app asks you about the ones the model is unsure of. It needs Python 3.9 or newer and nothing else: no packages, no internet.

To stay small (8 MB instead of 1.1 GB) it uses only a TF-IDF model, rewritten in plain Python. You paste only titles, so it is trained on titles without the buyer, which did better on the validation set than the version trained with buyers. `src/export.py` trains it, writes the model files and checks them against scikit-learn: the same answer on all 1,238 test tenders. What being small costs:

| On the 1,238 test tenders | Accuracy | Right category in the top three |
|---|---|---|
| Released blend, title and buyer | 67.5% | 88% |
| **The app, title only** | **63.8%** | **85%** |

It is at least 50% sure on 72% of them, and right on 76% of those. `python make_zip.py` builds the download. The model files are not in this repo, so run `python src/export.py` first.

## Run it

```
pip install -r requirements.txt
dvc repro                                        # prepare, train, blend, compare (the LLM step needs Ollama)
uvicorn serve:app --app-dir src --port 8008
curl -X POST http://127.0.0.1:8008/classify -H "content-type: application/json" -d "{\"title\": \"Furnizim me goma dimerore\"}"
python src/monitor.py
```

The data and models are not in this repo: the source does not state a licence, so they are kept in a private DVC store. To rebuild them, download the full OCDS file for Kosovo to `data/raw/full.jsonl.gz` and run `python src/fetch_labels.py`, which reads one notice page per second.

## Checks

- **CI gate** (`src/gate.py`): fails if the code or settings changed since the last run recorded in `dvc.lock`, or if the blend does not beat the baseline on both scores. CI checks the saved numbers. It does not retrain, because that needs a GPU and the data.
- **Drift monitor** (`src/monitor.py`): warns if the mix of predicted categories moves away from normal (PSI above 0.2), or if unsure predictions rise by more than 10 points. It waits for 500 predictions, because with 25 categories smaller samples raise false alarms. Tested through the API: 500 normal tenders gave no alert, and 500 from a category it never trained on ("various services") raised both.

## Limits

See the [model card](docs/model-card.md).
