# The Chord Engine — Dynamic Logic

How a piano performance's *sounding harmony* is turned into a chord label
timeline. Developed for Debussy's Arabesque No. 1 (performed by Lionel Yu)
and tuned against span-by-span human ground truth. The deterministic
reference implementation is [`chord_engine.py`](chord_engine.py); this
document explains **why** each rule exists.

## Philosophy

The harmony you *hear* is not the set of keys being pressed. It is a
weighted, decaying blend of everything ringing, re-anchored every time the
music takes a harmonic step. Three principles drive the design (all three
were specified by ear before implementation):

1. **Weight bias** — the louder a note, and the longer it sounds, the more
   it contributes to the perceived harmony.
2. **Decay** — a loud chord dominates soft follow-up notes for a while, but
   unless renewed it loses power and must yield to the next emergent
   harmony. The rate of yielding follows the rate of new information.
3. **The bass rules** — the bass line anchors harmony: recognize the bass
   note, notice when it changes.

## Stage 1 — What is ringing (pedal extension)

MIDI note-offs record key releases, but with the sustain pedal down the
strings keep ringing. Every note's offset is extended to the next pedal
lift (capped at +4 s). Harmony is computed over what *rings*, not what is
*held*.

## Stage 2 — Harmonic downbeats (when can the chord change?)

The timeline is partitioned at three kinds of events, then one chord is
assigned per interval. This "downbeat quantization" was the single biggest
accuracy win: humans hear one chord per bar-ish unit, not a continuous
re-estimate 30 times a second.

- **Bar-bass strikes** (the *bass note surfacer*). A bar-defining bass is
  **long-held (raw key duration), loud, and low**:
  `strength = min(raw_dur, 1.5) + 1.2·vel/127 + (60 − pitch)/20`, accepted
  above a threshold with ≥ 0.85 s spacing (a lower comparable note within
  the window takes over the bar). Ground truth showed human chord
  boundaries sit almost exactly on these strikes — including *re-strikes of
  the same pitch* (the theme's c♯ minor bars begin on a re-struck E2), so
  every bar bass is a downbeat, not just pitch changes. Quick arpeggio
  passing notes fail the strength test and are ignored — an early version
  that treated every low note as "the bass" ping-ponged hopelessly.
- **Melodic apexes.** Where no low register exists (the opening sweeps),
  harmony changes at the top of each arpeggio wave: highest pitch within
  ±0.55 s, above MIDI 72, ≥ 0.85 s apart.
- **Struck chords.** ≥ 3 notes within 90 ms is a struck chord — a direct
  announcement that the harmony changed.

## Stage 3 — One chord per interval (weight and decay)

For each interval between downbeats, build a 12-bin pitch-class profile:

- **Notes struck inside the interval** (the new information):
  `w = (vel/127)^1.5 × (1 + 0.5·min(sounding_dur, 2)/2)`
  — the louder/longer bias. Notes below MIDI 55 get ×1.25 (bass register
  carries harmony); the top note gets ×1.15 (melody).
- **Carry-over** (the decay): anything still ringing across the boundary
  contributes at `0.22 × exp(−age/3)`. This is how a harmony survives
  through quiet, pedal-washed moments (the label is *held* through pauses,
  never blanked — "none" appears only in true silence) while still
  yielding to fresh material at every downbeat.

## Stage 4 — Naming (template matching with musical priors)

14 chord qualities × 12 roots are scored:
`score = weighted_hit − 0.55·foreign_tones + priors`. The priors encode
things human ears do:

| Prior | Why |
|---|---|
| **Audible root** (+0.30 × root share; roots below 12% of max weight ineligible, except the bass anchor) | No rootless labels — an early version emitted "B7" with no B sounding. |
| **Bass position**: root +0.10, third +0.06, fifth +0.05 | Inversions read correctly: F♯m6-over-A, C♯m-over-E2, F♯7/A♯ vs "a♯ dim". |
| **Added-9th tolerance** (the 2nd degree scores 0.15 inside plain triads) | Debussy adds ninths everywhere; they are color, not foreign tones. |
| **sus2 demotion** | sus2 may only displace the same root's triad when the third is truly *absent* — a melody leaning on the ninth doesn't make E major "Esus2". |
| **Exotic-quality penalties** (dim/aug/half-dim/sus) | Plain triads win unless the evidence is strong. |
| **Extension gate** (a 6th/7th/9th must carry ≥ 14% of the weight to be *named*) | "A major", not "A6", when the sixth is a passing note. Matches how humans label. |

Adjacent intervals with the same label merge; leading silence is trimmed.

## Naming for audiences

Spelled-out qualities with classical case: **E major**, **c♯ minor 7**,
**A major 6**, **d♯ half-dim**, **B7** (dominants stay compact). Lowercase
root = minor family. See `display_name()`.

## Ground truth & accuracy

The performer annotated the first 45 s span-by-span (27 spans) in a
purpose-built annotator (dividers on a piano-roll timeline, SQLite-backed).
Against that ground truth this engine scores **44% exact / 74%
root-correct**, up from 19%/22% for the first naive attempt. Remaining
misses concentrate in relative-chord rotations (E6 vs c♯m7 contain the
same four pitch classes) and rootless dominants (a "B9" heard over a
long-decayed B). Parameters were selected by grid search directly against
the ground-truth database — with more annotated spans, re-running the
sweep improves the engine further.

## Failure modes learned along the way (so you don't repeat them)

1. **RMS/frame-level continuous estimation flickers.** Humans hear chords
   per bar. Quantize to downbeats.
2. **"Lowest sounding note" is not the bass.** A pedal-held low E masks
   the walking bass above it. The bass is the most recent *bar-defining
   strike* (duration + velocity + lowness).
3. **Suppressing old material on bass changes erases the context** needed
   to read arpeggiated harmony — carry it, attenuated, instead.
4. **Never blank during quiet.** Pedal ring keeps the harmony alive;
   clearing the label mid-pause contradicts what everyone hears.
5. **Every heuristic must be validated against ears, not theory.** The
   ground-truth annotator + evaluator loop found errors that no amount of
   armchair music theory did.
