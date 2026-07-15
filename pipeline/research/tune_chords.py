"""Review computed chords vs. actual MIDI content (run from pipeline/):
  ./venv/bin/python research/tune_chords.py [t_max]
Prints each chord segment in [0, t_max] with the sounding pitch names at its
midpoint (pedal-extended, in low->high order) so a human/AI can verify the
label against the notes.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import render as R

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

def pname(p):
    return f"{NAMES[p % 12]}{p // 12 - 1}"

t_max = float(sys.argv[1]) if len(sys.argv) > 1 else 62.0
notes = R.pedal_extend(R.load_notes(), R.load_pedal())
segs, bass_events, strikes = R.compute_chords(notes, debug=True)

print("chord-strike events:", " ".join(f"{t:.2f}" for t in strikes if t <= t_max))
print("bass-change events: ", " ".join(f"{t:.2f}->{pname(p)}" for t, p in bass_events if t <= t_max))
print()
for s0, s1, lbl, conf in segs:
    if s0 > t_max:
        break
    tm = (s0 + s1) / 2
    sounding = sorted({(n[2], pname(n[2])) for n in notes if n[0] <= tm <= n[1]})
    recent = sorted({(n[2], pname(n[2])) for n in notes if tm - 1.5 <= n[0] <= tm})
    print(f"{s0:6.2f}-{s1:6.2f}  {lbl:8s} conf {conf:.2f}")
    print(f"    held@mid: {' '.join(p[1] for p in sounding)}")
    print(f"    struck last 1.5s: {' '.join(p[1] for p in recent)}")
