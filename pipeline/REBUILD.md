# REBUILD.md — Recreating the Whole Process From Scratch

Step-by-step directions to rebuild this system on a clean machine, in order,
with pointers to the file that implements each piece. Written 2026-07-15
after the system was complete. Read alongside:
- `README.md` — day-to-day runbook (how to run what exists)
- `SPEC.md` — requirements and what "correct" means, feature by feature
- `CHORD_ENGINE.md` (in the arabesque-analysis repo) — chord logic deep-dive

**End result**: from one raw iPhone recording of a piano session (false
starts included), produce a polished performance video: keeper take only,
titles, Ken Burns motion, scrolling piano-roll + waveform panel, a
ground-truth-tuned chord analyzer with audience-friendly labels, harmonic
color tints, Debussy quotes at the quietest moments, and (optionally) a
scrolling engraved score. Plus the tooling to tune the chord engine against
human annotations.

---

## Phase 0 — Environment

macOS with:
1. `ffmpeg` on PATH (`brew install ffmpeg`).
2. Python ≥ 3.12. Create the venv **inside `pipeline/`**:
   `python3 -m venv venv && ./venv/bin/pip install -r requirements.txt`
   (numpy, pillow, mido; add `verovio resvg-py` for the score overlay).
3. Modal CLI authenticated to the `musical-basics` workspace
   (`pip install modal && modal token new`) — GPU transcription.
4. Fonts (stock on macOS): Didot, Cochin, Snell Roundhand, Georgia,
   **Apple Symbols** (chord ♯/♭ glyphs — Didot lacks them).
5. A browser + Chrome for headless GUI screenshots (optional).

## Phase 1 — Transcribe the raw recording (ByteDance → MIDI)

*File: `transcribe.py` (Modal app, self-contained).*

```bash
ffmpeg -y -i "<recording>.MOV" -ac 1 -ar 16000 build/full16k.wav
modal run transcribe.py --input-path build/full16k.wav --output-path build/full.mid
```

- Model: ByteDance `piano_transcription_inference` (note F1 0.9677,
  pedal F1 0.9186) on a Modal T4. ~7 min audio ≈ 2 min wall.
- Transcribe the **whole session** (false starts too) — take detection
  needs it. Keep sustain pedal CC64 — the chord engine uses it.
- The function accepts raw bytes so nothing needs public hosting
  (the deployed HTTP variant needs a public URL; `modal run` doesn't).

## Phase 2 — Find the keeper take (note space, not audio space)

*Files: `research/analyze_takes.py`, `analyze_midi.py`, `analyze_midi2.py`,
`verify_take.py` (worked examples from the Arabesque session).*

Method (why: expressive ~2 s pauses look identical to breakdowns in RMS):
1. List MIDI onset gaps > 1.5 s → candidate boundaries.
2. Match the piece's opening pitch motif (first ~16 pitches) at each
   candidate: full restarts repeat the motif; musical pauses continue
   with new material. Watch for aborted openings (motif once, stop).
3. Replay test at every internal gap of the winning take: mess-up =
   the following ~8 notes duplicate the preceding ~25 s; musical pause =
   new material. Cross-check against the recap (same gap at the same
   material twice = musical).
4. Cut points from RMS: start ~1 s of room tone before the first onset
   (prior take's ring at noise floor), end after the final chord decays.
5. **Always eyeball one frame at the cut** — hands in position.

For the Arabesque session: keeper starts 122.08 s (cut 120.80), ends
433.50. Result: `take_start`/`take_end` in config.json.

## Phase 3 — config.json

Everything piece-specific lives here; the code has zero hardcoded values.
Copy the existing config.json and change: `source_video`, `output_video`,
`full_midi`, `workdir`, `take_start/end`, `title`, `end_card`, `quotes`.
Leave `chords`, `chord_tint`, `ken_burns`, `panel` alone unless re-tuning
(they encode the ground-truth-fitted behavior — see SPEC.md).

## Phase 4 — The renderer

*File: `render.py` (single file, config-driven).* Composites per frame:
Ken Burns (subpixel `PIL resize(box=...)`, incommensurate sinusoids) →
vignette+harmonic tint (one fused integer pass) → panel gradient →
scrolling strip (piano roll + mirrored waveform, one shared timeline,
center playhead, pre-rendered once as a huge image, windowed per frame) →
active-note glow → playhead → chord label → title/quotes/end-card fades.

```bash
./venv/bin/python render.py chords   # print harmony timeline (sanity)
./venv/bin/python render.py stills   # design-check PNGs — LOOK at them
./venv/bin/python render.py full     # final MP4, parallel by default
```

Performance model (measured): analysis is ~0.5 s total and cached
(`build/chords_<hash>.json`, auto-invalidated on MIDI/params change);
all cost is the frame loop. `full` splits frames across `render_workers`
(default 10) chunk processes → lossless concat → audio mux.
**Run renders from a foreground shell** — macOS throttles
background-spawned trees onto efficiency cores (10× slower).
20-core machine: ~1.8 min for a 5-min video.

## Phase 5 — The chord engine (the heart)

*Lives in `render.py` (`extract_bass_line`, `extract_apex_events`,
`chord_strike_events`, `score_pcs`, `compute_chords`); standalone
deterministic copy: `chord_engine.py` in the arabesque-analysis repo,
logic narrative in `CHORD_ENGINE.md`.*

One-paragraph summary: pedal-extend the notes; partition the timeline at
**harmonic downbeats** (bar-bass strikes = long+loud+low notes, melodic
apexes where no bass exists, ≥3-note struck chords); score **one chord
per interval** from notes struck inside it (`(vel/127)^1.5 ×
duration bonus`, register boosts) plus ringing carry-over at
`0.22·exp(-age/3)`; template-match 14 qualities × 12 roots with musical
priors (audible root, bass-position/inversion bonuses, added-9th
tolerance, sus2-only-if-third-absent, extension gate ≥14% to *name* a
6th/7th/9th). Labels display audience-friendly ("E major", "c♯ minor 7",
"B7"; lowercase = minor) in Didot + Apple Symbols accidentals.

**Do not re-derive parameters by theory.** They were fitted to human
ground truth (Phase 6). If rebuilding for a new piece/performer, expect
to re-run the tuning loop.

## Phase 6 — Ground-truth tuning loop

*Files: `research/annotator_server.py` (+ `annotator_template.html`),
`research/evaluate_chords.py`, `research/sweep_params.py`,
`research/tune_chords.py`.*

1. `./venv/bin/python research/annotator_server.py` → GUI at
   http://localhost:8765: piano roll + audio + the engine's segments as
   dividers, pre-labeled. Drag dividers, split (double-click), merge
   (select + Delete), rename spans; "none" = silence.
2. Persistence: SQLite `research/annotations.db` — every action committed;
   rolling 10-step undo/redo; tiered backups (L1 every 10 actions kept
   7 days, L2 every 100 kept 7 weeks, L3 every 1000 kept forever).
   **This DB is the irreplaceable artifact** — a JSON export lives in the
   arabesque-analysis repo (`ground_truth/`) as backup; the GUI's
   Download JSON button produces the same format.
3. `evaluate_chords.py [--until=45.1]` scores the engine (exact + root
   accuracy per span). `sweep_params.py` grid-searches parameters against
   the DB. `tune_chords.py` dumps notes-vs-labels for understanding WHY
   a span is wrong.
4. Loop: annotate more → evaluate → adjust logic/params → sweep →
   re-render. Achieved on 0-45 s: 44% exact / 74% root-correct (from
   19%/22% naive).

## Phase 7 — Harmonic color tints

*In `render.py` (`INTERVAL_ANGLES_DISSONANCE`, `pc_angle_xy`,
`xy_to_hue_sat`, `segment_colors`, `build_tint_track`); source of truth:
`MidiTrain Repos/miditrain-6/harmonic_regime_detector.py` +
`export_etme_data.py`.*

Absolute pitch classes (C = "1") on the dissonance circle; mass-weighted
vector centroid of each segment's pitch-class profile → hue = angle,
saturation = magnitude. Full-frame wash (HLS L 0.55, α ≈ 14%), crossfaded
in centroid space (0.6 s Hann), neutral in silence. Config: `chord_tint`.

## Phase 8 — Scrolling score overlay (optional)

*Files: `render_score.py`, `score_scroll.py`; DreamPlay ScrollView port.*
Needs `verovio` + `resvg-py` and a `score` config block (MusicXML path,
geometry). Engraves one endless horizontal system, aligns noteheads to the
performance MIDI by monotonic DTW, scrolls under a fixed playhead with
gold glow on sounding noteheads. Writes to `score.output_video`
(never touches the plain render's output). See README Stage 4b.

## Phase 9 — Verify (never skip)

- `ffprobe`: duration = take_end − take_start; h264 + aac.
- Extract frames at title / quote / chord / boundary / end-card times and
  **look at them** (chunk-boundary frame diff should match normal motion).
- Extract audio: near-silence before the first onset, first note at the
  expected offset, clean fade-out.
- Chord sanity: `render.py chords` — timeline should fit the piece's key.

## Phase 10 — Gotchas (hard-won; read before debugging)

1. IDE flags `import mido` missing — it lints system Python, not the
   venv. Ignore.
2. Didot has no ♯/♭ — chord labels mix Apple Symbols accidentals.
3. Piano-roll pitch range: clamp to the 2nd–99th percentile of note
   pitches or transcription outliers squash the roll.
4. PIL `resize(box=...)` does subpixel Ken Burns — no oversized frames.
5. **Foreground renders only** — background-spawned process trees get
   throttled to efficiency cores on macOS (~10× slower).
6. **Decoder cleanup deadlock**: an ffmpeg decoder blocked in write()
   ignores SIGTERM; `wait()` hangs forever. Close its stdout pipe first,
   then `kill()`. (Both render.py and render_score.py carry this fix.)
7. Background/monitor task notifications can fire prematurely — trust
   only direct `ffprobe` on the output + the `done:` line in the log.
8. The annotator server recomputes nothing — engine segments come from
   the shared `build/chords_<hash>.json` cache.
9. Deleting `research/annotations.db` re-seeds from the engine and
   **discards ground truth** — export JSON first.
10. Take detection: never trust RMS silence alone (expressive pauses);
    verify in note space (Phase 2).
