"""TEMPORARY (NT-055 (3), NT-374 criterion 3): deliberately failing tests to prove the CI annotations. Reverted in
the next commit; history keeps it."""
import pytest


class TestProofInClass:
    def test_fails_in_a_class(self):
        assert 1 == 2, "NT-055 proof: a test in a class"


@pytest.mark.parametrize("x", ["a", "b,c", "d:e"])
def test_fails_parametrised(x):
    assert x == "z", f"NT-055 proof: parametrised {x}"


def test_proof_01():
    raise RuntimeError("NT-055 proof 01: an error, not an assert")


def test_proof_02():
    assert False, "NT-055 proof 02"


def test_proof_03():
    assert False, "NT-055 proof 03"


def test_proof_04():
    assert False, "NT-055 proof 04"


def test_proof_05():
    assert False, "NT-055 proof 05"


def test_proof_06():
    assert False, "NT-055 proof 06"


def test_proof_07():
    assert False, "NT-055 proof 07"


def test_proof_08():
    assert False, "NT-055 proof 08"


def test_proof_09():
    assert False, "NT-055 proof 09"
