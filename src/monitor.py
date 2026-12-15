"""Compare live predictions (data/served.jsonl) with the validation predictions and flag drift.

python src/monitor.py   -> exit 1 if the class mix shifted (PSI > 0.2) or confidence dropped
"""
import collections, json, math, sys

from common import DATA, METRICS

MIN_ROWS = 500  # with 25 classes, PSI on fewer rows is mostly noise (see the README)


def psi(expected, actual, keys):
    """Population stability index: 0 = same mix, > 0.2 = a real shift. Half a count is added so empty classes don't blow up."""
    e_n, a_n = sum(expected.values()) + len(keys) / 2, sum(actual.values()) + len(keys) / 2
    total = 0.0
    for k in keys:
        e, a = (expected[k] + 0.5) / e_n, (actual[k] + 0.5) / a_n
        total += (a - e) * math.log(a / e)
    return total


def main():
    log = DATA / 'served.jsonl'
    live = [json.loads(l) for l in log.open(encoding='utf8')] if log.exists() else []
    if len(live) < MIN_ROWS:
        print(f'only {len(live)} live predictions, need {MIN_ROWS}')
        return 0
    normal = json.loads((METRICS / 'blend.json').read_text(encoding='utf8'))
    ref, usual = collections.Counter(normal['val_predicted_mix']), normal['val_low_confidence_share']
    now = collections.Counter(r['division'] for r in live)
    score = psi(ref, now, set(ref) | set(now))
    conf = sum(r['confidence'] for r in live) / len(live)
    low = sum(r['confidence'] < 0.5 for r in live) / len(live)
    print(json.dumps({'live_rows': len(live), 'psi': round(score, 3), 'mean_confidence': round(conf, 3),
                      'low_confidence_share': round(low, 3)}))
    alerts = []
    if score > 0.2:
        alerts.append(f'class mix drifted (PSI {score:.2f} > 0.2)')
    if low > usual + 0.1:
        alerts.append(f'{low:.0%} of predictions are low-confidence ({usual:.0%} on validation)')
    for a in alerts:
        print('ALERT', a)
    return 1 if alerts else 0


if __name__ == '__main__':
    sys.exit(main())
