"""Release gate for CI: the committed model metrics must be current and good enough.

Fails if the code or params changed since the last `dvc repro` (dvc.lock out of date),
or if the released model (the blend) doesn't beat the TF-IDF baseline on macro-F1 and accuracy.
"""
import hashlib, json, sys

import yaml

from common import METRICS, ROOT, params


def same(a, b):
    """dvc.lock writes 5.0e-5 as 5e-05, which PyYAML reads back as a string."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return a == b


problems = []
lock = yaml.safe_load((ROOT / 'dvc.lock').read_text(encoding='utf8'))['stages']
for stage in ('prepare', 'baseline', 'train', 'blend'):
    for dep in lock[stage]['deps']:
        path = ROOT / dep['path']
        if path.suffix == '.py' and hashlib.md5(path.read_bytes()).hexdigest() != dep['md5']:
            problems.append(f'{dep["path"]} changed since the last training run: run dvc repro')
    for section, values in lock[stage].get('params', {}).get('params.yaml', {}).items():
        want = params(section.split('.')[0])
        for key in section.split('.')[1:]:
            want = want[key]
        if not same(want, values):
            problems.append(f'params.yaml [{section}] changed since the last training run: run dvc repro')

blend = json.loads((METRICS / 'blend.json').read_text(encoding='utf8'))
base = json.loads((METRICS / 'baseline.json').read_text(encoding='utf8'))
for key in ('macro_f1', 'accuracy'):
    print(f'{key}: blend {blend[key]} | baseline {base[key]}')
    if blend[key] <= base[key]:
        problems.append(f"the blend's {key} ({blend[key]}) doesn't beat the baseline ({base[key]})")
if problems:
    print('FAIL\n- ' + '\n- '.join(sorted(set(problems))))
    sys.exit(1)
print('PASS')
