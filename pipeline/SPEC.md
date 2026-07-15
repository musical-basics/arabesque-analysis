# Video Creation Spec — Lionel's Requirements & What Makes This Process Unique

This documents the *requirements* behind the pipeline (as specified by
Lionel on 2026-07-14) and the design decisions that satisfy them. README.md
tells you how to run it; this tells you what "correct" means.

## 1. Keeper-take extraction

**Requirement.** A recording session is one continuous file containing
false starts and mess-ups; the deliverable shows only the final complete
performance, from its true beginning.

**Uniqueness.** Take detection is done in *note space*, not audio space.
The full session is transcribed to MIDI first, and the keeper take is found
by motif matching (where does the piece's opening pitch sequence restart?)
plus a replay test (a mess-up is followed by re-played material; a musical
pause is followed by new material). This matters because expressive playing
defeats RMS silence detection — in the Arabesque session, the performer's
~2 s luftpause 17 s into the piece looked identical to a breakdown in the
waveform, and appears at both the exposition and the recap (which is how we
proved it was musical). Aborted openings (motif stated once, then silence,
then restated) are recognized and skipped; the keeper is the last full
restart that reaches the end.

## 2. MIDI acquisition

**Requirement.** Use ByteDance's model ("GET THE MIDI via bytedance's
model"), accessed per the DreamPlay-Composer-3 setup.

**Implementation.** `piano_transcription_inference` (checkpoint note-F1
0.9677, pedal-F1 0.9186) on Modal serverless GPU, workspace
`musical-basics` — the same stack as DreamPlay's transcriber
(`DreamPlay-Composer-3/modal/transcriber.py`). Our `transcribe.py` variant
accepts local file bytes so nothing needs public hosting. Sustain pedal
(CC64) is kept and used by the chord engine.

## 3. Visualization panel (waveform + MIDI)

**Requirement.** A waveform animation driven by the audio, and a
visualization of the transcribed MIDI.

**Uniqueness.** Both share **one timeline and one playhead**: a bottom
panel scrolls right-to-left at a fixed 160 px/s with a glowing center
playhead; note bars (piano roll) sit directly above the mirrored waveform,
so a note crosses the playhead at the exact moment its sound peaks in the
waveform. Notes bloom white while sounding; played material dims behind the
playhead. Left hand renders amber, right hand ivory; brightness follows
velocity.

## 4. Ken Burns motion

**Requirement.** Light zoom in/out throughout for visual interest.

**Implementation.** Slow incommensurate sinusoids (zoom period 95 s, pan
periods 140/115 s) so motion never repeats or stops; zoom 1.01–1.09×; pan
amplitude scales with zoom so the crop never leaves the frame; a negative
x-bias drifts attention toward the hands. Subpixel crops via PIL
`resize(box=...)`.

## 5. Quotes ("drama matching")

**Requirement.** Real Debussy quotes appearing through the video, timed to
the audio waveform for dramatic fit.

**Implementation.** The smoothed RMS envelope (3 s Hann) is searched for
the N quietest, well-separated moments — quotes land in contemplative
valleys, never over climaxes, never over the title or outro. Typography:
Cochin italic with a Didot gold attribution, gentle 1.6 s fades.

## 6. Chord analyzer (weight-biased, decaying harmony)

**Requirement (Lionel's exact semantics).**
- Show the *existing harmony* — which chord is sounding now.
- **Weight-biased**: the longer a note sounds, the more it contributes;
  the louder a note, the more it contributes. (Example given: A-C-E-F-G
  all soft/short reads as an A-rooted seventh sonority; make the F loud
  and long and the harmony re-roots toward the F/minor-sixth reading.)
- **Decay**: a loud chord dominates soft follow-up notes for a while, but
  by ~1 s has lost ~60% of its power (unless re-struck) and must yield to
  the next emergent harmony.
- **Adaptive decay rate**: decay speed follows the rate of new
  information — fast, note-dense passages decay quickly; slow passages
  linger.

**Implementation — rev. 5, "downbeat-quantized", tuned against Lionel's
ground truth** (earlier frame-decay revisions are in git-less history; the
annotator DB is the source of truth for what "correct" means):

1. **Harmonic downbeats** partition the timeline:
   - *bar-bass strikes* — `extract_bass_line`: low-register notes (< MIDI
     60) scored by raw held-duration + velocity + lowness; only strong
     ones (θ = 1.6) with ≥ 0.85 s spacing count. These track the real
     bass line (the opening descent A-G#-F#-E-D#-C#-B, the theme's
     alternating E2/re-struck E2) and ignore arpeggio passing notes.
   - *melodic apexes* — `extract_apex_events`: where no bass exists (the
     opening sweeps), harmony changes at the top of each wave.
   - *struck chords* — ≥ 3 near-simultaneous onsets.
2. **One chord per interval**, scored from the notes struck inside it:
   `weight = (vel/127)^1.5 × (1 + 0.5·min(dur,2)/2)` (louder/longer →
   more, Lionel's core spec), plus still-ringing carry-over at
   `0.22 × exp(-age/3)` — the decay concept: old harmony yields to new
   information at each downbeat but persists through quiet (harmony is
   never blanked during pedal ring; "none" only in true silence).
3. **Template matching** (14 qualities × 12 roots) with:
   - audible-root bonus (+0.30 × root share) — no rootless labels,
     except the current bass anchor's root is always eligible;
   - bass-position bonuses: root +0.10 / third +0.06 / fifth +0.05
     (inversions: F#m6-over-A, C#m-over-E2 read correctly);
   - added-9th tolerance in plain triads (Debussy);
   - exotic-quality penalties, and sus2 only when the third is absent;
   - **extension gate**: a 6th/7th/9th may only be *named* when its tone
     carries ≥ 14% of the weight — "A major", not "A6", when the sixth
     is a passing note.
4. Adjacent equal labels merge; leading silence is trimmed.

**Ground truth & accuracy.** Lionel annotated 0-45 s span-by-span in the
annotator GUI (`research/annotator_server.py`, SQLite). Against those 27
spans the engine scores 44% exact / 74% root-correct, with remaining
misses concentrated in relative-chord rotations (E6 vs c#m7) and rootless
dominants (B9 with no B sounding). Tools: `research/evaluate_chords.py`
(scoring), `research/sweep_params.py` (parameter search),
`research/tune_chords.py` (notes-vs-labels inspection). More annotated
ground truth → rerun the sweep → better parameters.

## 6b. Harmonic color tints (miditrain-6)

**Requirement.** Tint the video per chord using the harmonic-regime →
color mapping from `MidiTrain Repos/miditrain-6`.

**Implementation.** Faithful port of `harmonic_regime_detector.py` /
`export_etme_data.py`: absolute pitch classes (C = "1") sit on the
**dissonance circle** (`INTERVAL_ANGLES_DISSONANCE`); the mass-weighted
vector centroid of each chord segment's pitch-class profile (same weights
as the chord engine, including carry-over) gives **hue = centroid angle,
saturation = centroid magnitude**. Rendered as a full-frame color wash
(HLS, lightness 0.55, alpha ≈ 14%, saturation-scaled), crossfaded in
centroid space with a 0.6 s Hann kernel so hue drifts smoothly between
chords, fading to neutral in silence. Config: `chord_tint` block.

## 6c. Scrolling sheet music (DreamPlay ScrollView port)

**Requirement.** Show the engraved score scrolling in sync with the
performance, top-right, feathered into the frame — the same mechanism as
`DreamPlay-Composer-3/components/score/ScrollView.tsx`.

**Mechanism.** The app renders the score as one endless horizontal system
(OSMD), holds a cursor at a fixed fraction of the viewport
(`cursorPosition`), and scrolls so the current position stays under the
cursor, driven by measure/beat **anchors** (score position → audio time)
interpolated between (`findCurrentPosition`), with a lerp catch-up for
smoothness and per-note highlight/glow effects.

**Offline port** (`score_scroll.py` + `render_score.py`). Verovio engraves
the MusicXML with `breaks: none` → one horizontal SVG system, rasterized
(resvg) to an ivory-on-transparent strip; numeric BPM marks from recorded
tempo maps are stripped (verbal ones kept). Anchors come from monotonic
DTW between score onsets (pitch sets from the timemap + notehead x from
the SVG) and performance-MIDI onset clusters — Dice pitch-set similarity,
skip penalties asymmetric because transcriptions contain spurious onsets.
x(t) is anchor-interpolated per frame, Hann-smoothed (`scroll_smooth`, the
lerp stand-in), and forced monotonic. Sounding events glow gold under a
fixed playhead. The panel sits under the centered text layers and ducks to
`duck_alpha` while title/quotes/end-card are visible; a separable sine²
feather mask blends it into the frame. Same engineering rules as
everything else: cached artifacts keyed on inputs, all tunables in the
`score` config block, nothing piece-specific in code.

## 7. Titles

Opening card in Didot (letterspaced heading, gold rule with center diamond,
italic composer, small credit) over the first ~10 s; Snell Roundhand
"fin." end card with a gold caption as the final chord decays and the frame
dims; fade from black in, fade to black out; audio fades matched.

## 8. Engineering requirements

**Idempotent** — artifacts are files; stages skip existing outputs; same
inputs → same video. **Fungible** — all piece-specific data (paths, cuts,
text, quotes) lives in `config.json`; the code contains zero references to
any particular recording. **Modular** — transcribe / detect / configure /
render are separate stages communicating only through files, so any stage
can be swapped (e.g., a different transcription model) without touching the
rest.
