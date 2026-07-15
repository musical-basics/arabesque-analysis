"""
Weight-biased, decay-aware piano chord analyzer — deterministic reference
implementation.

Given note events transcribed from a piano performance (e.g. by ByteDance's
piano_transcription_inference), produces a chord timeline:
    [(t0, t1, label, confidence), ...]

The algorithm is fully deterministic: same notes in, same chords out.
See CHORD_ENGINE.md for the reasoning behind every rule; parameters were
tuned against human span-by-span ground truth for Debussy's Arabesque No. 1
(performance by Lionel Yu, 2026-07-14).

Standalone usage (requires mido only for the CLI):
    python chord_engine.py performance.mid            # full timeline
    python chord_engine.py performance.mid --until 45 # first 45 seconds

Library usage:
    from chord_engine import analyze
    segs = analyze(notes, pedal, dur)   # notes: [(on, off, pitch, vel)],
                                        # pedal: [(t, is_down)], dur: seconds
"""
import bisect
import numpy as np

# ----------------------------------------------------------------- config
DEFAULTS = {
    # per-note weighting (the core spec: louder & longer notes matter more)
    "velocity_exponent": 1.5,
    "duration_bonus": 0.5,
    "duration_cap": 2.0,
    "bass_boost": 1.25,          # low-register notes carry harmony
    "bass_split": 55,            # ...below this MIDI pitch
    "top_note_boost": 1.15,      # melody note gets a mild boost
    # decay across downbeats: ringing material carries over, attenuated
    "carry_weight": 0.22,
    # harmonic downbeat detection
    "bass_register": 60,         # a bass line lives below this pitch
    "bass_strength_min": 1.6,    # bar-bass threshold (dur+vel+lowness)
    "bass_min_spacing": 0.85,    # min seconds between bar basses
    "apex_min_pitch": 72,        # melodic apexes only above this
    "chord_strike_min_notes": 3, # >=3 simultaneous notes = struck chord
    "chord_strike_window": 0.09,
    # template scoring
    "root_presence_bonus": 0.30, # a chord's root should audibly sound
    "bass_root_bonus": 0.10,     # bass = root (inversions get less)
    "complexity_penalty": 0.015,
    "extension_min_share": 0.14, # name a 6th/7th/9th only if substantial
    "min_total_weight": 0.08,    # below this: silence -> no chord
}

PC_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

CHORD_TPL = {
    "":     [(0, 1.0), (4, .85), (7, .6), (2, .15)],  # (2,.15): added 9th is color
    "m":    [(0, 1.0), (3, .85), (7, .6), (2, .12)],
    "dim":  [(0, 1.0), (3, .85), (6, .75)],
    "aug":  [(0, 1.0), (4, .85), (8, .75)],
    "sus4": [(0, 1.0), (5, .85), (7, .6)],
    "sus2": [(0, 1.0), (2, .85), (7, .6)],
    "7":    [(0, 1.0), (4, .9), (7, .55), (10, .8)],
    "9":    [(0, 1.0), (4, .85), (7, .45), (10, .7), (2, .45)],
    "maj7": [(0, 1.0), (4, .9), (7, .55), (11, .8)],
    "m7":   [(0, 1.0), (3, .9), (7, .55), (10, .8)],
    "6":    [(0, 1.0), (4, .9), (7, .55), (9, .75)],
    "m6":   [(0, 1.0), (3, .9), (7, .55), (9, .75)],
    "m7b5": [(0, 1.0), (3, .8), (6, .75), (10, .75)],
    "dim7": [(0, 1.0), (3, .8), (6, .75), (9, .75)],
}
# uncommon qualities need extra evidence to displace a plain triad
QUALITY_PENALTY = {"dim": .08, "dim7": .06, "m7b5": .07, "aug": .07,
                   "sus2": .10, "sus4": .05, "9": .03}
# an extension may only be NAMED if its tone carries real weight
EXT_GATE = {"7": [10], "maj7": [11], "m7": [10], "6": [9], "m6": [9], "9": [10, 2]}

# audience-friendly display names; True = minor family (lowercase root)
QUALITY_DISPLAY = {
    "": ("major", False), "m": ("minor", True),
    "dim": ("diminished", True), "dim7": ("diminished 7", True),
    "m7b5": ("half-dim", True), "aug": ("augmented", False),
    "sus2": ("sus2", False), "sus4": ("sus4", False),
    "7": ("7", False), "9": ("9", False),
    "maj7": ("major 7", False), "m7": ("minor 7", True),
    "6": ("major 6", False), "m6": ("minor 6", True),
}


def display_name(label):
    """'F#m7' -> 'f# minor 7' ; 'B7' -> 'B7' ; 'E' -> 'E major'"""
    root, rest, acc = label[0], label[1:], ""
    if rest.startswith("#"):
        acc, rest = "#", rest[1:]
    quality, minor = QUALITY_DISPLAY.get(rest, (rest, False))
    root = root.lower() if minor else root
    if quality in ("7", "9"):
        return f"{root}{acc}{quality}"
    return f"{root}{acc} {quality}".strip()


# ------------------------------------------------------------- utilities
def pedal_extend(notes, pedal, max_ext=4.0):
    """Extend note-offs while the sustain pedal is down: the harmony is
    what RINGS, not what is held by fingers."""
    out = []
    pt = [p[0] for p in pedal]
    for on, off, p, v in notes:
        i = bisect.bisect_right(pt, off) - 1
        if i >= 0 and pedal[i][1]:
            j = i + 1
            while j < len(pedal) and pedal[j][1]:
                j += 1
            rel = pedal[j][0] if j < len(pedal) else off + max_ext
            off = min(max(off, rel), off + max_ext)
        out.append((on, off, p, v))
    return out


# -------------------------------------------- harmonic downbeat detection
def extract_bass_line(raw_notes, cfg):
    """Bar-bass extraction ("bass note surfacer").

    A bar-defining bass is long-held (RAW key duration, pre-pedal),
    loud, and low; quick arpeggio passing notes are not. Every bar bass
    is a harmonic downbeat — even a re-strike of the same pitch.
    Ground truth showed human chord boundaries sit almost exactly on
    these strikes. Returns [(t, pitch)].
    """
    bars = []
    for on, off, p, v in raw_notes:
        if p >= cfg["bass_register"]:
            continue
        strength = min(off - on, 1.5) + 1.2 * (v / 127.0) + (60 - p) / 20.0
        if strength < cfg["bass_strength_min"]:
            continue
        if bars and on - bars[-1][0] < cfg["bass_min_spacing"]:
            if p < bars[-1][1] and strength >= bars[-1][2] - 0.3:
                bars[-1] = (bars[-1][0], p, strength)  # lower note wins the bar
            continue
        bars.append((on, p, strength))
    return [(t, p) for t, p, s in bars]


def extract_apex_events(notes, cfg):
    """Melodic apexes: where no bass exists (high arpeggio sweeps),
    harmony changes at the top of each wave."""
    seq = [(n[0], n[2]) for n in notes]
    apexes = []
    for on, p in seq:
        if p < cfg["apex_min_pitch"]:
            continue
        if any(q > p for t2, q in seq if on - 0.55 <= t2 <= on + 0.55 and t2 != on):
            continue
        if apexes and on - apexes[-1] < 0.85:
            continue
        apexes.append(on)
    return apexes


def chord_strike_events(notes, cfg):
    """>= N near-simultaneous onsets = a struck chord = a harmony change."""
    ots = sorted(n[0] for n in notes)
    events, i = [], 0
    while i < len(ots):
        j = i
        while j + 1 < len(ots) and ots[j + 1] - ots[i] <= cfg["chord_strike_window"]:
            j += 1
        if j - i + 1 >= cfg["chord_strike_min_notes"]:
            events.append(ots[j])
        i = j + 1
    return events


# ---------------------------------------------------------------- scoring
def score_pcs(w, bass_p, cfg):
    """Template-match a 12-bin pitch-class weight vector -> (label, score)."""
    total = w.sum()
    if total <= 0:
        return None, 0.0
    wn = w / total
    bass_pc = bass_p % 12 if bass_p < 128 else None
    best, best_s, scores = None, -9.0, {}
    for r in range(12):
        if w[r] < 0.12 * w.max() and r != bass_pc:
            continue  # a root must audibly sound (bass anchor always eligible)
        for qual, tpl in CHORD_TPL.items():
            if qual in EXT_GATE and any(
                    wn[(r + iv) % 12] < cfg["extension_min_share"]
                    for iv in EXT_GATE[qual]):
                continue
            imp_sum = sum(i[1] for i in tpl)
            hit = sum(imp * wn[(r + iv) % 12] for iv, imp in tpl)
            in_pcs = {(r + iv) % 12 for iv, _ in tpl}
            miss = sum(wn[p] for p in range(12) if p not in in_pcs)
            s = (hit / imp_sum * 2.2 - 0.55 * miss
                 - cfg["complexity_penalty"] * (len(tpl) - 3)
                 + cfg["root_presence_bonus"] * wn[r]
                 - QUALITY_PENALTY.get(qual, 0.0))
            if bass_pc is not None:
                bass_iv = (bass_pc - r) % 12
                if bass_iv == 0:
                    s += cfg["bass_root_bonus"]
                elif bass_iv in (3, 4) and any(iv == bass_iv for iv, _ in tpl):
                    s += 0.06   # first inversion (bass = 3rd)
                elif bass_iv == 7 and any(iv == 7 for iv, _ in tpl):
                    s += 0.05   # second inversion (bass = 5th)
            scores[(r, qual)] = s
            if s > best_s:
                best, best_s = (r, qual), s
    if best and best[1] == "sus2":
        # sus2 only when the third is truly absent (added 9ths are color)
        r = best[0]
        third_w = max(wn[(r + 4) % 12], wn[(r + 3) % 12])
        maj_s, min_s = scores.get((r, ""), -9), scores.get((r, "m"), -9)
        if third_w > 0.04 and max(maj_s, min_s) >= best_s - 0.12:
            best = (r, "" if maj_s >= min_s else "m")
    return (PC_NAMES[best[0]] + best[1] if best else None), max(best_s, 0.0)


# ------------------------------------------------------------------ main
def analyze(raw_notes, pedal, dur, cfg=None):
    """raw_notes: [(onset_s, offset_s, midi_pitch, velocity)] sorted by onset,
    with RAW key-release offsets. pedal: [(t, is_down)]. dur: total seconds.
    Returns [(t0, t1, label, confidence)]."""
    cfg = {**DEFAULTS, **(cfg or {})}
    notes = pedal_extend(raw_notes, pedal)
    onsets = np.array([n[0] for n in notes])

    downbeats = sorted(
        set(t for t, _ in extract_bass_line(raw_notes, cfg))
        | set(extract_apex_events(notes, cfg))
        | set(chord_strike_events(notes, cfg)))
    bounds = [0.0]
    for b in downbeats + [dur]:
        if b - bounds[-1] >= 0.25:
            bounds.append(b)
    bounds[-1] = dur

    bass_line = extract_bass_line(raw_notes, cfg)
    segs = []
    for k in range(len(bounds) - 1):
        b0, b1 = bounds[k], bounds[k + 1]
        lo = np.searchsorted(onsets, b0 - 1e-6)
        hi = np.searchsorted(onsets, b1 - 1e-6)
        w = np.zeros(12)
        first_on = None
        for on, off, p, v in notes[lo:hi]:            # struck in interval
            if first_on is None:
                first_on = on
            dur_in = max(min(off, b1) - on, 0.05)
            s = ((v / 127.0) ** cfg["velocity_exponent"]
                 * (1 + cfg["duration_bonus"] * min(dur_in, cfg["duration_cap"])
                    / cfg["duration_cap"]))
            if p < cfg["bass_split"]:
                s *= cfg["bass_boost"]
            w[p % 12] += s
        w_in = w.sum()
        clo = np.searchsorted(onsets, b0 - 8.0)
        for on, off, p, v in notes[clo:lo]:           # ringing carry-over
            if off > b0 + 0.05:
                s = (v / 127.0) ** cfg["velocity_exponent"] * \
                    cfg["carry_weight"] * np.exp(-(b0 - on) / 3.0)
                if p < cfg["bass_split"]:
                    s *= cfg["bass_boost"]
                w[p % 12] += s
        if w.sum() < cfg["min_total_weight"]:
            segs.append([b0, b1, None, 0.0])
            continue
        bass_p = 128
        for t, p in bass_line:
            if t <= b0 + 0.15:
                bass_p = p
            else:
                break
        lbl, conf = score_pcs(w, bass_p, cfg)
        if w_in > 0 and first_on is not None and first_on - b0 > 0.35 and \
                not any(n[1] > b0 + 0.05 for n in notes[clo:lo]):
            segs.append([b0, first_on, None, 0.0])    # trim leading silence
            segs.append([first_on, b1, lbl, conf])
        else:
            segs.append([b0, b1, lbl, conf])

    merged = []
    for s in segs:
        if merged and merged[-1][2] == s[2]:
            merged[-1][1] = s[1]
            merged[-1][3] = max(merged[-1][3], s[3])
        else:
            merged.append(list(s))
    return [tuple(s) for s in merged if s[2] is not None]


def load_midi(path):
    """MIDI file -> (raw_notes, pedal, dur). Requires mido."""
    import mido
    mid = mido.MidiFile(path)
    events, pedal = [], []
    for track in mid.tracks:
        t, tempo, active = 0.0, 500000, {}
        for msg in track:
            t += mido.tick2second(msg.time, mid.ticks_per_beat, tempo)
            if msg.type == "set_tempo":
                tempo = msg.tempo
            elif msg.type == "note_on" and msg.velocity > 0:
                active.setdefault(msg.note, []).append((t, msg.velocity))
            elif msg.type in ("note_off", "note_on"):
                if active.get(msg.note):
                    on, vel = active[msg.note].pop(0)
                    events.append((on, t, msg.note, vel))
            elif msg.type == "control_change" and msg.control == 64:
                pedal.append((t, msg.value >= 64))
    events.sort()
    dur = max(e[1] for e in events) + 2.0 if events else 0.0
    return events, sorted(pedal), dur


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    until = next((float(a.split("=")[1]) for a in sys.argv[1:]
                  if a.startswith("--until")), None)
    notes, pedal, dur = load_midi(args[0])
    for t0, t1, lbl, conf in analyze(notes, pedal, dur):
        if until and t0 > until:
            break
        print(f"{t0:8.2f} - {t1:8.2f}   {lbl:8s}  {display_name(lbl):16s} conf {conf:.2f}")
