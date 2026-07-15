"""Find the start of the final complete take from transcribed MIDI."""
import mido

mid = mido.MidiFile("full.mid")
notes = []  # (onset_sec, pitch, velocity)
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
print(f"total notes: {len(notes)}, span {notes[0][0]:.2f}s - {notes[-1][0]:.2f}s")

# gaps between consecutive onsets > 1.5s
print("\nOnset gaps > 1.5s:")
for i in range(1, len(notes)):
    gap = notes[i][0] - notes[i - 1][0]
    if gap > 1.5:
        a, b = notes[i - 1][0], notes[i][0]
        print(f"  {a:7.2f} -> {b:7.2f}  gap {gap:5.2f}s   [{int(a//60)}:{a%60:05.2f} -> {int(b//60)}:{b%60:05.2f}]")

def pitches_after(t0, n=16):
    return [p for (t, p, v) in notes if t >= t0][:n]

opening = pitches_after(0, 16)
print(f"\nOpening motif (first 16 pitches of attempt 1): {opening}")

candidates = [0, 18, 44, 58, 106, 112, 137, 220, 342]
for c in candidates:
    seq = pitches_after(c, 16)
    # similarity: longest common prefix allowing pitch match
    match = sum(1 for a, b in zip(opening, seq) if a == b)
    print(f"  t>={c:5.1f}s: first pitches {seq[:12]}  prefix-match {match}/16")
