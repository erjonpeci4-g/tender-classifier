import json, sys
from array import array
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / 'app'))
import start  # noqa: E402
from model import Model, char_parts, word_parts  # noqa: E402


def test_letter_pieces_match_scikit_learn():
    # TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5)) on 'me a'
    assert list(char_parts('me a')) == [' m', 'me', 'e ', ' me', 'me ', ' me ', ' a', 'a ', ' a ']


def test_words_and_pairs():
    assert list(word_parts('goma | e dimërore të')) == ['goma', 'dimërore', 'të', 'goma dimërore', 'dimërore të']


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """Two categories and two known words."""
    (tmp_path / 'info.json').write_text(json.dumps({'classes': ['25', '45'], 'scale': 0.001, 'bias': [0, 0]}))
    (tmp_path / 'vocabulary.json').write_text(json.dumps([[], ['goma', 'rruga']]))
    (tmp_path / 'idf.bin').write_bytes(array('f', [1, 1]).tobytes())
    (tmp_path / 'weights.bin').write_bytes(array('h', [3000, -3000, -3000, 3000]).tobytes())
    monkeypatch.setattr(start, 'model', Model(tmp_path))


def test_sorts_titles_and_skips_empty_lines(tiny):
    out = start.sort(['  Furnizim me  GOMA ', '', 'rruga'])
    assert [(t['title'], t['top'][0]['code']) for t in out] == [('Furnizim me GOMA', '25'), ('rruga', '45')]
    assert out[0]['top'][0]['sure'] > 0.99


def test_unknown_words_give_no_false_certainty(tiny):
    assert start.sort(['xyz'])[0]['top'][0]['sure'] == 0.5


@pytest.mark.parametrize('bad', [None, 'text', [1], [], ['  '], ['a'] * 501, ['a' * 501]])
def test_refuses_bad_input(tiny, bad):
    with pytest.raises(ValueError):
        start.sort(bad)
