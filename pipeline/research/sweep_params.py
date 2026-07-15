"""Parameter sweep for the chord engine against ground truth (run from pipeline/):
  ./venv/bin/python research/sweep_params.py [--until=45.1]
Mutates render.CH in-process, recomputes chords, scores exact/root accuracy.
"""
import sys, os, re, json, itertools, sqlite3

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import render as R
from research.evaluate_chords import parse_label

until = 45.1
for a in sys.argv[1:]:
    if a.startswith("--until="):
        until = float(a.split("=")[1])

c = sqlite3.connect(os.path.join(HERE, "annotations.db"))
spans = json.loads(c.execute("SELECT json FROM doc WHERE id=1").fetchone()[0])
c.close()
gt = [(s["t0"], s["t1"], parse_label(s["label"])) for s in spans if s["t0"] < until]

NOTES = R.pedal_extend(R.load_notes(), R.load_pedal())


def evaluate():
    segs = R.compute_chords(NOTES)

    def engine_at(t):
        for s0, s1, lbl, _ in segs:
            if s0 <= t <= s1:
                return lbl
        return None

    n_exact = n_root = 0
    for t0, t1, exp in gt:
        k = max(1, int((t1 - t0 - 0.2) / 0.25))
        samples = [engine_at(t0 + 0.15 + i * 0.25) for i in range(k)]
        maj = max(set(samples), key=samples.count)
        exact = maj == exp
        root_ok = (maj is not None and exp is not None and
                   re.match(r"^[A-G]#?", maj).group() == re.match(r"^[A-G]#?", exp).group())
        n_exact += exact
        n_root += exact or root_ok
    return n_exact, n_root


GRID = {
    "extension_min_share": [0.06, 0.10, 0.14],
    "carry_weight": [0.22, 0.35],
    "complexity_penalty": [0.015, 0.04],
    "bass_root_bonus": [0.10, 0.16],
}
base = dict(R.CH)
best = None
for combo in itertools.product(*GRID.values()):
    R.CH.update(dict(zip(GRID.keys(), combo)))
    e, r = evaluate()
    line = "  ".join(f"{k}={v}" for k, v in zip(GRID.keys(), combo))
    print(f"exact {e:2d}/{len(gt)}  root {r:2d}/{len(gt)}   {line}", flush=True)
    if best is None or (e, r) > (best[0], best[1]):
        best = (e, r, dict(zip(GRID.keys(), combo)))
R.CH.clear(); R.CH.update(base)
print(f"\nBEST: exact {best[0]} root {best[1]}  {best[2]}")
