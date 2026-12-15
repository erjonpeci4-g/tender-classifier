import json, os
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
DATA = ROOT / 'data'
PREP = DATA / 'prepared'
METRICS = ROOT / 'metrics'
os.environ.setdefault('MLFLOW_TRACKING_URI', f'sqlite:///{(ROOT / "mlflow.db").as_posix()}')
os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT', '1')


def params(section):
    return yaml.safe_load((ROOT / 'params.yaml').read_text(encoding='utf8'))[section]


def read(name):
    return [json.loads(l) for l in (PREP / f'{name}.jsonl').open(encoding='utf8')]


def labels():
    return json.loads((PREP / 'labels.json').read_text(encoding='utf8'))


def text(row):
    """What the models see: the tender title and the buyer."""
    return f"{row['title'].strip()} | {row['buyer'].strip()}"


def save_metrics(name, m):
    METRICS.mkdir(exist_ok=True)
    (METRICS / f'{name}.json').write_text(json.dumps(m, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
