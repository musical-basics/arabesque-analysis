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

## Repository layout

- **[pipeline/REBUILD.md](pipeline/REBUILD.md)** — step-by-step directions
  to rebuild the entire process from scratch (environment → transcription →
  take detection → renderer → chord engine → ground-truth tuning → color
  tints → score overlay → verification → gotchas).
- **[pipeline/](pipeline/)** — the full working source: `render.py`
  (renderer + chord engine + tints), `render_score.py`/`score_scroll.py`
  (scrolling engraved score), `transcribe.py` (Modal GPU transcription),
  `config.json` (all piece-specific values), `research/` (annotator
  server/GUI, evaluator, parameter sweep, take-detection worked examples),
  plus the runbook (`README.md`) and spec (`SPEC.md`).
- **[ground_truth/](ground_truth/)** — the performer's span-by-span chord
  annotations (the irreplaceable tuning data; the live copy is the
  annotator's SQLite DB).

Accuracy against the performer's own ground truth (first 45 s, 27 spans):
**44% exact, 74% root-correct** — remaining misses are mostly
relative-chord rotations and rootless dominants. The engine is part of a
larger performance-video pipeline (keeper-take detection, piano-roll +
waveform visualization, chord display).
