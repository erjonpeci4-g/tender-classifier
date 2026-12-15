import collections, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from monitor import psi  # noqa: E402


def test_psi_zero_for_same_mix():
    a = collections.Counter({'45': 50, '33': 30, '30': 20})
    assert psi(a, a, set(a)) < 1e-9


def test_psi_flags_a_big_shift():
    a = collections.Counter({'45': 50, '33': 30, '30': 20})
    b = collections.Counter({'45': 5, '33': 30, '30': 65})
    assert psi(a, b, set(a)) > 0.2


def test_psi_handles_new_class():
    a = collections.Counter({'45': 50})
    b = collections.Counter({'45': 40, '72': 10})
    assert psi(a, b, {'45', '72'}) > 0


def test_psi_stays_calm_when_rare_classes_are_missing():
    a = collections.Counter({'45': 700, '33': 90, '21': 2, '17': 2})
    b = collections.Counter({'45': 440, '33': 60})
    assert psi(a, b, set(a)) < 0.2
