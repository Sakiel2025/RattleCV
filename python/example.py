"""Run from the repo root with python python/example.py after building cvpipe."""
from rattlecv import Frame, run_batch

rows = [(0, 0, 4, 4, 0, 70), (0, 0, 4, 4, 0, 90), (5, 5, 7, 7, 1, 80)]
print(run_batch([Frame(rows, minimum=70), Frame(rows, minimum=85)]))
