"""The TF-IDF model in plain Python, so the app needs no packages. src/export.py writes the files in model/."""
import json, math, re, sys
from array import array
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent / 'model'


def char_parts(text):
    """Pieces of 2 to 5 letters inside each word, as scikit-learn's char_wb cuts them."""
    for word in text.split():
        word = f' {word} '
        for n in range(2, 6):
            yield word[:n]
            if n >= len(word):
                break
            for i in range(1, len(word) - n + 1):
                yield word[i:i + n]


def word_parts(text):
    """Words of two letters or more, and pairs of them."""
    words = re.findall(r'\b\w\w+\b', text)
    yield from words
    yield from map(' '.join, zip(words, words[1:]))


class Model:
    def __init__(self, folder=HERE):
        info = json.loads((folder / 'info.json').read_text(encoding='utf8'))
        self.classes, self.bias, self.scale = info['classes'], info['bias'], info['scale']
        chars, words = json.loads((folder / 'vocabulary.json').read_text(encoding='utf8'))
        self.parts = [(char_parts, {p: i for i, p in enumerate(chars)}),
                      (word_parts, {p: i for i, p in enumerate(words, len(chars))})]
        self.idf, self.weights = array('f'), array('h')
        self.idf.frombytes((folder / 'idf.bin').read_bytes())
        self.weights.frombytes((folder / 'weights.bin').read_bytes())
        if sys.byteorder == 'big':
            self.idf.byteswap()
            self.weights.byteswap()

    def probs(self, title):
        """How likely each category is, in the order of self.classes."""
        text, k = title.strip().lower(), len(self.classes)
        score = list(self.bias)
        for cut, ids in self.parts:
            found = Counter(ids[p] for p in cut(text) if p in ids)
            value = {i: (1 + math.log(n)) * self.idf[i] for i, n in found.items()}
            length = math.sqrt(sum(v * v for v in value.values())) or 1
            for i, v in value.items():
                v *= self.scale / length
                for c, w in enumerate(self.weights[i * k:i * k + k]):
                    score[c] += v * w
        top = max(score)
        e = [math.exp(s - top) for s in score]
        return [x / sum(e) for x in e]

    def top(self, title, n=3):
        """The n best categories, as their two-digit codes."""
        best = sorted(zip(self.probs(title), self.classes), reverse=True)[:n]
        return [{'code': code, 'sure': round(p, 4)} for p, code in best]
