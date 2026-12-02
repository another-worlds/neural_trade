"""Writes tests/fixtures/nt340_probe_values.json; run with PYTHONPATH at the OLD src (1f97e4ce)."""
import json, sys
sys.path.insert(0, "D:/Разобрать/nt/nt_340/tests")
import neural_trade  # noqa
from test_probe_values_nt340 import probe_cell_values
json.dump(probe_cell_values(), open(sys.argv[1], "w"), indent=1, sort_keys=True)
