"""Verify the final take (>=122.08s) has no mess-up signatures; find cut points."""
import mido, wave, numpy as np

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
            notes.append((t, msg.note))
notes.sort()
times = [n[0] for n in notes]
pitches = [n[1] for n in notes]

TAKE = 122.08
idx = [i for i, t in enumerate(times) if t >= TAKE]

# for each gap >1.4s inside the take, check if the 8 notes after the gap
# duplicate a sequence in the 25s before the gap (mess-up = replay)
print("Gap self-duplication check (final take):")
for k in range(1, len(idx)):
    i = idx[k]
    gap = times[i] - times[i - 1]
    if gap > 1.4:
        after = pitches[i:i + 8]
        # search in prior 25s window
        lo = next(j for j in range(len(times)) if times[j] >= times[i] - 27)
        best = 0
        for j in range(lo, i - 8):
            m = sum(1 for a, b in zip(after, pitches[j:j + 8]) if a == b)
            best = max(best, m)
        flag = "  <-- POSSIBLE MESS-UP (replayed material)" if best >= 7 else ""
        print(f"  gap {gap:4.2f}s at {times[i-1]:7.2f} -> {times[i]:7.2f} [{int(times[i]//60)}:{times[i]%60:05.2f}]  dup {best}/8{flag}")

print(f"\nLast note onset: {times[-1]:.2f}s")

# RMS around candidate cut region 120.0-122.2 to find quietest start point
W = wave.open("analysis.wav", "rb")
sr = W.getframerate()
x = np.frombuffer(W.readframes(W.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
W.close()
print("\nRMS (dB) 119.5-122.4 in 100ms steps:")
for t0 in np.arange(119.5, 122.4, 0.1):
    seg = x[int(t0 * sr):int((t0 + 0.1) * sr)]
    db = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)
    print(f"  {t0:6.2f}  {db:6.1f}")

# end: audio level after last onset to pick end fade point
print("\nRMS (dB) 426.5-435.9 in 0.5s steps:")
for t0 in np.arange(426.5, 435.5, 0.5):
    seg = x[int(t0 * sr):int((t0 + 0.5) * sr)]
    db = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)
    print(f"  {t0:6.2f}  {db:6.1f}")
