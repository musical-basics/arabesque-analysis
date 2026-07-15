"""Score the chord engine against human ground truth (run from pipeline/):
  ./venv/bin/python research/evaluate_chords.py            # reads annotations.db
  ./venv/bin/python research/evaluate_chords.py file.json  # or an exported JSON

Ground truth = the annotator's SQLite database (research/annotations.db,
span partition maintained by annotator_server.py) or a downloaded JSON.
Spans labeled "none" mean no chord should be shown. Accepted label forms:
  "E", "E major", "e minor", "c# minor 7", "F#7", "Amaj7", "B sus4",
  "d# half-dim", "A major 6", "none"/"n.c."/"-" (no chord / silence).
A bare lowercase root ("c#") means minor; bare uppercase ("A") means major.

Prints per-annotation results and overall exact/root accuracy — the tuning
target for compute_chords parameters.
"""
import sys, os, re, json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import render as R

PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
QUAL = {
    "": None,  # resolved by root case
    "major": "", "maj": "", "M": "",
    "minor": "m", "min": "m", "m": "m",
    "7": "7", "dom7": "7", "dominant 7": "7", "7th": "7",
    "9": "9", "9th": "9", "dom9": "9", "dominant 9": "9",
    "major 7": "maj7", "maj7": "maj7", "M7": "maj7", "major 7th": "maj7",
    "minor 7": "m7", "min7": "m7", "m7": "m7", "minor 7th": "m7",
    "major 6": "6", "6": "6", "maj6": "6", "major 6th": "6", "6th": "6",
    "minor 6": "m6", "m6": "m6", "min6": "m6", "minor 6th": "m6",
    "sus2": "sus2", "sus 2": "sus2", "sus4": "sus4", "sus 4": "sus4",
    "dim": "dim", "diminished": "dim",
    "dim7": "dim7", "diminished 7": "dim7", "dim 7": "dim7",
    "half-dim": "m7b5", "half dim": "m7b5", "half-diminished": "m7b5",
    "half diminished": "m7b5", "m7b5": "m7b5", "ø": "m7b5", "ø7": "m7b5",
    "half diminished 7": "m7b5", "half dim 7": "m7b5", "half-dim 7": "m7b5",
    "aug": "aug", "augmented": "aug",
}


def parse_label(text):
    """-> internal label like 'F#m7', or None for no-chord, or raise ValueError"""
    t = text.strip()
    if t.lower() in ("none", "n.c.", "nc", "-", "silence", "rest", ""):
        return None
    # slash / poly chords ("Fm/A", "F minor over A major"): use the upper chord
    t = re.split(r"\s+over\s+|/", t, flags=re.IGNORECASE)[0].strip()
    m = re.match(r"^([A-Ga-g])\s*([#♯b♭]?)\s*(.*)$", t)
    if not m:
        raise ValueError(f"can't parse {text!r}")
    root_ch, acc, rest = m.groups()
    pc = PC[root_ch.upper()]
    if acc in ("#", "♯"):
        pc += 1
    elif acc in ("b", "♭"):
        pc -= 1
    pc %= 12
    rest = rest.strip().lower()
    if rest not in QUAL:
        raise ValueError(f"unknown quality {rest!r} in {text!r}")
    q = QUAL[rest]
    if q is None:
        q = "m" if root_ch.islower() else ""
    name = R.PC_NAMES[pc]
    return name + q


def load_ground_truth():
    if len(sys.argv) > 1:
        return json.load(open(sys.argv[1]))["annotations"]
    db_path = os.path.join(HERE, "annotations.db")
    if os.path.exists(db_path):
        import sqlite3
        c = sqlite3.connect(db_path)
        j = c.execute("SELECT json FROM doc WHERE id=1").fetchone()[0]
        c.close()
        return json.loads(j)
    return json.load(open(os.path.join(HERE, "chord_ground_truth.json")))["annotations"]


def main():
    until = None
    for a in sys.argv[1:]:
        if a.startswith("--until="):
            until = float(a.split("=")[1])
            sys.argv.remove(a)
            break
    anns = sorted(load_ground_truth(), key=lambda a: a.get("t0", a.get("t", 0)))
    if until is not None:
        anns = [a for a in anns if a.get("t0", a.get("t", 0)) < until]
    expected = []
    for i, a in enumerate(anns):
        if "t0" in a:  # region format from the GUI
            t0, t1 = a["t0"], a["t1"]
        else:  # legacy point format: holds until the next annotation
            t0 = a["t"]
            nxt = anns[i + 1]
            t1 = nxt.get("t0", nxt.get("t")) if i + 1 < len(anns) else min(t0 + 8, R.DUR)
        expected.append((t0, t1, parse_label(a["label"]), a["label"]))

    notes = R.pedal_extend(R.load_notes(), R.load_pedal())
    segs = R.compute_chords(notes)

    def engine_at(t):
        for s0, s1, lbl, _ in segs:
            if s0 <= t <= s1:
                return lbl
        return None

    n_exact = n_root = n = 0
    print(f"{'time':>12}  {'expected':<16} {'engine (majority in span)':<28} verdict")
    for t0, t1, exp, raw in expected:
        # majority engine label across the annotated span
        samples = [engine_at(t0 + 0.15 + k * 0.25) for k in range(max(1, int((t1 - t0 - 0.2) / 0.25)))]
        maj = max(set(samples), key=samples.count) if samples else None
        exact = maj == exp
        root_ok = (maj is not None and exp is not None and
                   re.match(r"^[A-G]#?", maj).group() == re.match(r"^[A-G]#?", exp).group())
        n += 1
        n_exact += exact
        n_root += exact or root_ok
        mark = "OK" if exact else ("~root" if root_ok else "WRONG")
        cover = samples.count(maj) / len(samples)
        print(f"{t0:7.2f}s     {raw:<16} {str(maj):<12} ({cover:.0%} of span)   {mark}")
    print(f"\n{n} annotations: exact {n_exact}/{n} ({n_exact/n:.0%}), "
          f"root-correct {n_root}/{n} ({n_root/n:.0%})")


if __name__ == "__main__":
    main()
