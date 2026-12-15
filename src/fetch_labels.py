"""Add the real CPV code to a sample of tenders from Kosovo's open procurement data.

The bulk OCDS file (data/raw/full.jsonl.gz) has titles but no CPV codes, so each tender's
notice page on e-Prokurimi is read once (1 request per second) for its CPV field.
Resumable: tenders already in data/raw/labels.jsonl are skipped.

python src/fetch_labels.py --n 12000
"""
import argparse, gzip, json, random, re, sys, time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).parent.parent
RAW = ROOT / 'data' / 'raw'
PAGE = 'https://e-prokurimi.rks-gov.net/SPIN_PROD/application/ipn/DocumentManagement/DokumentPodaciFrm.aspx?id={}'
WAIT = 1.0
s = requests.Session()
s.headers['User-Agent'] = 'Mozilla/5.0 (research; tender classifier)'


def tenders():
    for line in gzip.open(RAW / 'full.jsonl.gz', 'rt', encoding='utf8'):
        r = json.loads(line)
        t = r['tender']
        doc = next((d['url'] for d in t.get('documents', []) if d.get('documentType') == 'tenderNotice'), '')
        m = re.search(r'id=(\d+)', doc)
        if not m or not t.get('title', '').strip():
            continue
        yield {'ocid': r['ocid'], 'doc_id': int(m.group(1)), 'date': r['date'][:10], 'title': t['title'],
               'buyer': (t.get('procuringEntity') or {}).get('party', {}).get('name', ''),
               'category': t.get('mainProcurementCategory'), 'value': (t.get('value') or {}).get('amount')}


def cpv(doc_id):
    for attempt in range(3):
        try:
            time.sleep(WAIT * (attempt + 1))
            r = s.get(PAGE.format(doc_id), timeout=60)
            r.raise_for_status()
            page = BeautifulSoup(r.content, 'html.parser', from_encoding='windows-1252')
            span = page.select_one('span[id$=uiCpvCaption]')
            cells = span.find_parent('td').find_next_siblings('td') if span else []
            return ' '.join(cells[0].get_text(' ', strip=True).split()) if cells else None
        except requests.RequestException:
            if attempt == 2:
                return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=12000)
    ap.add_argument('--since', default='2019-01-01')
    a = ap.parse_args()
    out = RAW / 'labels.jsonl'
    done = {json.loads(l)['ocid'] for l in out.open(encoding='utf8')} if out.exists() else set()
    pool = [t for t in tenders() if t['date'] >= a.since]
    random.Random(42).shuffle(pool)
    todo = [t for t in pool[:a.n] if t['ocid'] not in done]
    print(f'{len(pool)} tenders since {a.since}; {len(done)} done, {len(todo)} to fetch', flush=True)
    with out.open('a', encoding='utf8') as f:
        for k, t in enumerate(todo, 1):
            t['cpv'] = cpv(t['doc_id'])
            f.write(json.dumps(t, ensure_ascii=False) + '\n')
            f.flush()
            if k % 250 == 0:
                print(k, 'fetched', flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
