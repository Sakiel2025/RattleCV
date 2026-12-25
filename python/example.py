"""Run from the repo root with python python/example.py after building cvpipe."""
import rattlecv as rcv

rows = [(0, 0, 4, 4, 0, 70), (0, 0, 4, 4, 0, 90), (5, 5, 7, 7, 1, 80)]
print(rcv.run_batch([rcv.Frame(rows, minimum=70), rcv.Frame(rows, minimum=85)]))
