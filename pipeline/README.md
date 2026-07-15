# Piano Performance Video Pipeline — AI Runbook

Turn a raw, single-file piano recording (with false starts) into a polished
performance video: keeper take only, titles, Ken Burns motion, scrolling
MIDI piano-roll + waveform panel, weighted-decay chord analyzer, and
composer quotes placed at the quietest moments.

This runbook is written for a future AI (or human) so the whole process can
be re-run or adapted to a new recording without re-deriving anything.
Read `SPEC.md` for *why* each piece works the way it does.

## Design principles

- **Idempotent** — every stage writes a named artifact and skips work if it
  already exists (delete an artifact to force that stage to re-run). Running
  any stage twice produces the same result.
- **Fungible** — nothing piece-specific lives in code. A new recording means
  a new `config.json` (paths, take bounds, titles, quotes); the code is
  untouched.
- **Modular** — four independent stages connected only by files:
  transcribe → detect take → configure → render. Each can be re-run alone.

## Prerequisites

- `ffmpeg` on PATH (`/opt/homebrew/bin/ffmpeg`).
- Python venv with `numpy pillow mido`:
  `python3 -m venv venv && ./venv/bin/pip install numpy pillow mido`
- Modal CLI authenticated (`~/.local/bin/modal`, workspace `musical-basics`)
  for GPU transcription. Already set up on this machine.
- macOS fonts (already present): Didot, Cochin, Snell Roundhand, Apple Symbols.

## Stage 1 — Transcribe the FULL recording to MIDI (ByteDance model)

The transcription drives both take-detection and the visualization, so
transcribe the *whole* recording (false starts included) once:

```bash
ffmpeg -y -i "<recording>.MOV" -ac 1 -ar 16000 build/full16k.wav
modal run transcribe.py --input-path build/full16k.wav --output-path build/full.mid
```

`transcribe.py` runs ByteDance `piano_transcription_inference` (with sustain
pedal CC64 output) on a Modal T4. ~7 min of audio ≈ 2 min wall clock. The
image is cached in the `musical-basics` workspace. Skip if `full.mid` exists.

## Stage 2 — Find the keeper take

**Do not trust silence/RMS gaps alone**: this performer takes ~2 s expressive
pauses mid-piece that look identical to breakdowns in the waveform.
Use the MIDI notes:

1. List onset gaps > 1.5 s — candidate boundaries.
2. Extract the first ~16 pitches after each candidate and compare with the
   piece's opening motif (first notes of attempt #1). Full restarts match
   the motif; expressive pauses continue with different material.
3. Watch for *aborted openings*: motif statements that stop after one phrase
   (the keeper start is the last motif statement that runs to the end).
4. Verify no mess-ups inside the candidate take: at every internal onset gap
   > 1.4 s, check whether the ~8 notes after the gap duplicate a sequence
   from the preceding ~25 s (a mess-up = replayed material; a musical pause
   = new material). Cross-check suspicious gaps against the recap — the same
   gap appearing at the same musical material twice is a musical pause.
5. Pick cut points from RMS: start where the pre-take audio has decayed to
   the noise floor (~1 s of room tone before the first onset); end after the
   final chord decays (~6 s past the last onset).

Worked examples of all of this live in `research/` (`analyze_takes.py`,
`analyze_midi.py`, `analyze_midi2.py`, `verify_take.py` — written for the
2026-07-14 Arabesque session; adjust paths/times when reusing).
Always confirm the start cut visually: extract one frame at the proposed
start; hands should be in position, previous take's ring decayed.

## Stage 3 — Configure

Copy/edit `config.json`. Everything piece-specific is here:

- `source_video`, `output_video`, `full_midi`, `workdir`
- `take_start` / `take_end` — from Stage 2 (seconds in the source video)
- `title`, `end_card` — text for the cards
- `quotes` — composer quotes; they are auto-placed at the N quietest
  well-separated moments (`quote_window` bounds them away from the
  title/outro; `quote_min_spacing` keeps them apart)
- `chords` — the weighted-decay harmony engine parameters (see SPEC.md;
  defaults implement the agreed semantics — don't tune casually)
- `ken_burns` — zoom depth/periods and pan bias (negative x bias drifts
  toward the player's hands on the left)

## Stage 4 — Render

```bash
./venv/bin/python render.py chords    # print the harmony timeline; sanity-check
                                      # against the piece's key before rendering
./venv/bin/python render.py stills    # design-check PNGs into workdir — LOOK at them
./venv/bin/python render.py full      # final MP4 (~12 fps render speed, ~13 min for 5 min video)
```

`render.py full` regenerates the take audio (`take_audio.wav`) only if
missing, decodes the source through an ffmpeg pipe, composites everything
per frame, and encodes x264 CRF 18 + AAC. Output plays anywhere.

## Stage 4b — Render with scrolling sheet music (optional)

`render_score.py` is render.py plus a scrolling engraved-score panel in the
top-right corner (the DreamPlay-Composer "ScrollView" mechanism, ported
offline — see `score_scroll.py`). It writes to `score.output_video`, never
touching the plain render's output.

```bash
./venv/bin/python score_scroll.py            # build/check strip + alignment only
./venv/bin/python render_score.py stills     # design-check PNGs (still_s_*.png)
./venv/bin/python render_score.py full       # final MP4 -> score.output_video
```

Needs `verovio` + `resvg-py` in the venv and a `score` section in
config.json (`musicxml`, `output_video`, geometry/feather/duck params).
How it works: Verovio engraves the MusicXML as ONE endless horizontal
system; note onsets (pitch sets + notehead x) are aligned to the
performance MIDI by monotonic DTW (expect ≥90% of events anchored — the
build prints the rate and hard-fails under 50%); per frame the strip
scrolls so the interpolated position sits under a fixed playhead, with
a smoothing window standing in for the app's lerp catch-up. Sounding
noteheads get a gold glow; the whole panel is feathered into the frame
and ducks to `duck_alpha` while the title/quotes/end-card are visible.
Artifacts `score_strip.png` + `score_sync.json` are cached in workdir,
keyed on the .mxl/MIDI/geometry (delete to force rebuild).

### Performance

The cost is the per-frame compositing loop, not the analysis (the chord
engine runs in ~0.1 s and its output is cached to `build/chords_<hash>.json`,
shared with the annotator server and auto-invalidated when the MIDI, take
bounds, or chord params change). `full` renders in parallel by default:
the frame range is split across `render_workers` (config, default 10)
chunk processes, concatenated losslessly, then muxed with audio. Use
`--workers 1` for the old single-process behavior. On a 20-core machine
this takes the 5-minute video from ~13 min to ~2 min.

### Verify (always)

- `ffprobe` the output: duration = `take_end - take_start`, h264 + aac.
- Extract frames at title/quote/chord/end-card times and *look at them*.
- Extract audio; check: near-silence before first onset, loud first note at
  the expected offset, fade-out at the end.

## Chord-engine tuning loop (ground truth)

When the computed chords are wrong, don't guess at parameters — collect
ground truth and tune against it:

1. `./venv/bin/python research/annotator_server.py` → serves the GUI at
   http://localhost:8765 (piano roll + audio + engine reference band).
2. The timeline is a contiguous partition into chord spans separated by
   **dividers**, pre-seeded from the engine's own segments. Drag dividers
   to fix boundaries, double-click a span to split it, select a divider +
   Delete to merge, click a span to rename ("E major", "F#7", "none").
3. Everything persists instantly to SQLite (`research/annotations.db`):
   rolling 10-step undo/redo (⌘Z/⇧⌘Z), plus automatic backups —
   level 1 every 10 actions (kept 7 days), level 2 every 100 (kept
   7 weeks), level 3 every 1000 (kept forever); restore from the
   header dropdown.
4. `./venv/bin/python research/evaluate_chords.py` → reads the DB
   directly; per-span verdicts + exact/root accuracy.
5. Adjust `compute_chords` logic / `config.json` params; re-run step 4
   until accuracy is right; then re-render.

Deleting `research/annotations.db` re-seeds from the engine's current
output (do this only intentionally — it discards the ground truth).

`research/tune_chords.py` (notes-vs-labels dump) remains useful for
spotting *why* a label wins at a given moment.

## Gotchas learned the hard way

- The IDE may flag `import mido` as missing — it lints against system
  Python, not the venv. Ignore.
- Didot has no ♯/♭ glyphs; chord labels mix Didot letters with Apple
  Symbols accidentals (`chord_label_img`).
- Background/monitor task notifications on this machine can fire
  prematurely/spuriously for long renders. Trust only direct foreground
  checks: `ffprobe` succeeding on the output + the `done:` line in the log.
- PIL `Image.resize(box=...)` does subpixel Ken Burns cropping — no need
  for oversized intermediate frames.
- Piano-roll pitch range: clamp to the 2nd–99th percentile of note pitches;
  transcription outliers otherwise squash the roll.
