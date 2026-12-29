"""Builds dist/tender-classifier.zip with only what someone needs to run the app.

python make_zip.py
"""
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
FILES = ['start.py', 'model.py', 'page.html', 'example.json', 'model/info.json', 'model/vocabulary.json', 'model/idf.bin',
         'model/weights.bin', *[f'fonts/montserrat-latin-{w}-normal.woff2' for w in (500, 600, 800)], 'fonts/OFL.txt']

out = HERE / 'dist' / 'tender-classifier.zip'
out.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(HERE / 'app' / f, f'tender-classifier/{f}')
print(out, f'{out.stat().st_size / 1e6:.1f} MB')
