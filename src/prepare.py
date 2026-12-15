"""Clean the fetched labels and split them by date: data/prepared/{train,val,test,various}.jsonl"""
import collections, json, random, re, unicodedata

from common import DATA, PREP, params



def fix(s):
    """Some CPV captions on the site are UTF-8 read as cp1250: 'ndĂ«rtimi' -> 'ndërtimi'."""
    return re.sub('Ă[«‹§‡]', lambda m: m.group().encode('cp1250').decode('utf8'), s)


p = params('prepare')
rows, seen = [], set()
for line in (DATA / 'raw' / 'labels.jsonl').open(encoding='utf8'):
    r = json.loads(line)
    m = re.match(r'(\d{2})\d{6}-\d\s*(.*)', r.get('cpv') or '')
    if not m:
        continue
    title = ' '.join(unicodedata.normalize('NFC', r['title']).strip(' "\'“”’').split())
    key = (title.lower(), r['buyer'])
    if not title or key in seen:  # the same tender is often re-published
        continue
    seen.add(key)
    rows.append(dict(r, title=title, division=m.group(1), cpv_name=fix(m.group(2))))

various = [r for r in rows if r['division'] in p['drop']]
rows = [r for r in rows if r['division'] not in p['drop']]
old = [r for r in rows if r['date'] < p['test_from']]
counts = collections.Counter(r['division'] for r in old)
keep = sorted(d for d, n in counts.items() if n >= p['min_per_class'])
# the division's name, taken from its top-level code (e.g. 45000000 Pune ndërtimi) where we have it
names = {}
for r in rows:
    if r['cpv'].startswith(r['division'] + '000000'):
        names[r['division']] = r['cpv_name']
for r in rows:
    names.setdefault(r['division'], r['cpv_name'])

old = [r for r in old if r['division'] in keep]
new = [r for r in rows if r['date'] >= p['test_from'] and r['division'] in keep]
random.Random(42).shuffle(old)
n_val = int(len(old) * p['val_share'])
split = {'train': old[n_val:], 'val': old[:n_val], 'test': new, 'various': various}

PREP.mkdir(parents=True, exist_ok=True)
for name, part in split.items():
    with (PREP / f'{name}.jsonl').open('w', encoding='utf8') as f:
        for r in part:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
(PREP / 'labels.json').write_text(json.dumps({d: names[d] for d in keep}, indent=2, ensure_ascii=False) + '\n',
                                  encoding='utf8')
print({k: len(v) for k, v in split.items()}, f'{len(keep)} classes, left out:',
      {d: n for d, n in counts.items() if d not in keep})
