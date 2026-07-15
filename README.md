# arabesque-analysis

Chord analysis engine for solo piano performances, developed on Debussy's
Arabesque No. 1 (performed by Lionel Yu) and tuned against span-by-span
human ground truth.

- **[CHORD_ENGINE.md](CHORD_ENGINE.md)** — the dynamic logic: philosophy,
  every rule, why it exists, and the failure modes that shaped it.
- **[chord_engine.py](chord_engine.py)** — deterministic reference
  implementation (numpy only; mido for the MIDI CLI). Same notes in, same
  chords out.

```bash
pip install numpy mido
python chord_engine.py performance.mid          # chord timeline
python chord_engine.py performance.mid --until=45
```

Input is a piano MIDI transcription (e.g. ByteDance
`piano_transcription_inference`, which supplies the sustain-pedal CC64
the engine uses). Output:

```
    1.28 -     2.43   A6        A major 6        conf 0.72
    2.43 -     3.65   G#m       g# minor         conf 0.66
    3.65 -     4.84   F#m6      f# minor 6       conf 0.61
    ...
```

Accuracy against the performer's own ground truth (first 45 s, 27 spans):
**44% exact, 74% root-correct** — remaining misses are mostly
relative-chord rotations and rootless dominants. The engine is part of a
larger performance-video pipeline (keeper-take detection, piano-roll +
waveform visualization, chord display).
