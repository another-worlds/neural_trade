"""The AFTER code with criterion 5 (the shortened failure line) switched off, so the board diff can separate it."""
import runpy
import sys

from neural_trade.experiments import leaderboard as lb

lb._status_short = lambda r, g: g.detail
sys.argv[0] = __file__.replace("dump_noshort.py", "dump_boards.py")
runpy.run_path(sys.argv[0], run_name="__main__")
