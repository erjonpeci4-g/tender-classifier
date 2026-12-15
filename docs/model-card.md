# Model card: Kosovo tender classifier

| | |
|---|---|
| **What it is** | Predicts the CPV division (2 digits, 25 categories) of a Kosovo public tender from its title and buyer |
| **Model** | 0.3 × fine-tuned `FacebookAI/xlm-roberta-base` + 0.7 × TF-IDF with logistic regression |
| **Language** | Albanian |
| **Output** | The top three categories with a confidence, and a flag when the best one is under 50% |
| **Version** | December 2026 |
| **Owner** | Erjon Peci |

## Intended use

Suggesting a category so tenders are easier to search, filter or check. A person should confirm it, above all when the low-confidence flag is on.

**Not for** scoring bids or bidders, or any decision about who gets a contract. It should not replace the official CPV code.

## Data

- 12,000 tenders sampled from Kosovo's open procurement data (2019 to March 2026), with the CPV code read from each public notice page.
- After cleaning: 7,178 for training, 797 for validation, 1,238 for testing (2025 onward).
- Left out: "various services" (division 93, 1,569 tenders), which buyers use as a catch-all, and divisions with fewer than 60 older examples. Tenders from those categories still get one of the 25 answers, and it will be wrong.
- 20 test titles also appear word for word in the training or validation data, from other buyers.

## Performance

67.5% accuracy and 0.609 macro-F1 on the test set. Full table: `metrics/blend_report.txt`.

- **Strong:** financial services (F1 0.92), construction (0.88), transport (0.88).
- **Weak:** paper products (0.18, only 7 test examples), wood and timber products (0.38), repair and maintenance (0.39).

## Known problems

- About one in three answers is wrong. Use the top three or the confidence.
- Repair and maintenance tenders are sometimes labelled as the thing being repaired (servicing a car becomes vehicle parts).
- Construction is over a quarter of the data, so unclear titles lean towards it.
- The same kind of tender is sometimes coded differently by different buyers, and the model learns that noise.
- Only titles and buyers are read, not the tender documents.

## Monitoring

`src/monitor.py` compares live predictions with the validation set. Retrain when it warns, or when buyers start using new categories.
