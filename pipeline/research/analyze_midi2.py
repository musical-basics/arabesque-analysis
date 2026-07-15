"""Deeper take-boundary analysis via note-sequence matching."""
import mido

mid = mido.MidiFile("full.mid")
notes = []
for track in mid.tracks:
    t = 0
    tempo = 500000
    for msg in track:
        t += mido.tick2second(msg.time, mid.ticks_per_beat, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        if msg.type == "note_on" and msg.velocity > 0:
            notes.append((t, msg.note, msg.velocity))
notes.sort()
times = [n[0] for n in notes]
pitches = [n[1] for n in notes]

def show(t0, t1, label):
    print(f"\n--- {label}  [{t0}-{t1}s] ---")
    sel = [(t, p, v) for (t, p, v) in notes if t0 <= t <= t1]
    line = "  ".join(f"{t:.1f}:{p}" for (t, p, v) in sel)
    print(line)

# The three from-the-top starts and their stumbles
show(44.5, 62, "attempt2 fresh start -> stumble at 58.6")
show(113.5, 142, "attempt from top at 113.8 -> gap at 136.8 -> resume 138.98")

# subsequence match: query = pitches after 138.98, search in rest of take
def find_matches(query, min_run=8):
    res = []
    n = len(pitches)
    q = len(query)
    for i in range(n - q):
        run = sum(1 for a, b in zip(query, pitches[i:i+q]) if a == b)
        if run >= min_run:
            res.append((times[i], run))
    return res

after_gap = [p for (t, p, v) in notes if t >= 138.98][:12]
before_gap = [p for (t, p, v) in notes if t <= 136.83][-12:]
print(f"\nbefore gap (<=136.83): {before_gap}")
print(f"after gap (>=138.98): {after_gap}")

print("\nOccurrences of the AFTER-GAP sequence elsewhere (>=9/12 match):")
for t0, run in find_matches(after_gap, 9):
    print(f"  at {t0:7.2f}s  [{int(t0//60)}:{t0%60:05.2f}]  match {run}/12")

print("\nOccurrences of the BEFORE-GAP sequence elsewhere (>=9/12 match):")
for t0, run in find_matches(before_gap, 9):
    print(f"  at {t0:7.2f}s  [{int(t0//60)}:{t0%60:05.2f}]  match {run}/12")
