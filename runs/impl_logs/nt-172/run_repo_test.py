import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1] + "/tests")
import test_stored_cells_nt172 as t
t.REPO = Path("D:/Разобрать/nt/neural_trade")
t.test_every_stored_cell_that_matched_its_spec_cell_still_matches()
print("repository test PASSED against", t.REPO)
