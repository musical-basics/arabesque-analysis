"""
Piano performance video renderer — config-driven, idempotent, reusable.

Takes a raw performance recording + a full-session MIDI transcription and
produces a titled, quote-annotated video of the keeper take with a scrolling
piano-roll / waveform panel, a weighted-decay chord analyzer, and Ken Burns
motion. All piece-specific values live in config.json — nothing in this file
is specific to one recording.

Usage:
  python render.py stills   [--config config.json]   # design-check PNGs -> workdir
  python render.py full     [--config config.json]   # final MP4 -> output_video
  python render.py chords   [--config config.json]   # print harmony timeline

Prerequisites: ffmpeg on PATH; venv with numpy, pillow, mido (see README.md).
Intermediate audio files are created in workdir on first run and reused
afterwards (delete them to force regeneration).
"""
import os, sys, json, argparse, subprocess, wave, time, hashlib
import numpy as np
import mido
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# ---------------------------------------------------------------- config
ap = argparse.ArgumentParser()
ap.add_argument("mode", nargs="?", default="stills", choices=["stills", "full", "chords"])
ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json"))
ap.add_argument("--workers", type=int, default=None,
                help="parallel chunk renderers for 'full' (default: config render_workers or 10)")
ap.add_argument("--chunk", default=None, help="internal: frame range f0:f1")
ap.add_argument("--chunk-out", default=None, help="internal: chunk output path")
ARGS = ap.parse_args() if __name__ == "__main__" else ap.parse_args([])
CFG = json.load(open(ARGS.config))

SRC = CFG["source_video"]
OUT = CFG["output_video"]
MIDI = CFG["full_midi"]
WORK = CFG["workdir"]
START, END = CFG["take_start"], CFG["take_end"]
DUR = END - START
FPS = CFG["fps"]
NF = int(round(DUR * FPS))
W, H = 1920, 1080
P = CFG["panel"]
PXS = P["px_per_second"]
PLAYHEAD_X = W // 2
PANEL_Y0 = P["gradient_top"]
STRIP_H = P["strip_height"]
STRIP_Y = H - STRIP_H
ROLL_H = P["roll_height"]
WAVE_CY = P["wave_center"]
WAVE_HMAX = P["wave_halfheight"]
KB = CFG["ken_burns"]
CH = CFG["chords"]

GOLD = (212, 175, 110)
IVORY = (242, 235, 216)
AMBER = (205, 155, 88)
GLOW = (255, 246, 215)
F = "/System/Library/Fonts/Supplemental/"
SYMBOLS_FONT = "/System/Library/Fonts/Apple Symbols.ttf"

os.makedirs(WORK, exist_ok=True)
TAKE_AUDIO = os.path.join(WORK, "take_audio.wav")
TAKE_MONO = os.path.join(WORK, "take_mono.wav")


def ensure_audio():
    """Idempotent: extract the take's audio (with fades) once."""
    if not os.path.exists(TAKE_AUDIO):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(START), "-to", str(END),
                        "-i", SRC, "-vn",
                        "-af", f"afade=t=in:st=0:d={CFG['audio_fade_in']},"
                               f"afade=t=out:st={DUR - CFG['audio_fade_out']}:d={CFG['audio_fade_out']}",
                        "-ac", "2", "-ar", "48000", TAKE_AUDIO], check=True)
    if not os.path.exists(TAKE_MONO):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", TAKE_AUDIO,
                        "-ac", "1", "-ar", "22050", TAKE_MONO], check=True)


# ---------------------------------------------------------------- MIDI
def load_notes():
    mid = mido.MidiFile(MIDI)
    events = []
    for track in mid.tracks:
        t = 0.0
        tempo = 500000
        active = {}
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
    return [(on - START, off - START, p, v)
            for (on, off, p, v) in sorted(events) if on >= START + 1.0]


def load_pedal():
    """sustain (CC64) events in take time: [(t, down_bool)]"""
    mid = mido.MidiFile(MIDI)
    ev = []
    for track in mid.tracks:
        t = 0.0
        tempo = 500000
        for msg in track:
            t += mido.tick2second(msg.time, mid.ticks_per_beat, tempo)
            if msg.type == "set_tempo":
                tempo = msg.tempo
            elif msg.type == "control_change" and msg.control == 64:
                ev.append((t - START, msg.value >= 64))
    return sorted(ev)


def pedal_extend(notes, pedal, max_ext=4.0):
    """extend note offs while sustain pedal is down (for harmony analysis)"""
    import bisect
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


# ------------------------------------------------------- chord inference
PC_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CHORD_TPL = {
    "":     [(0, 1.0), (4, .85), (7, .6), (2, .15)],   # (2,.15): added 9th is color, not a miss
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
# ("A major", not "A6", when the 6th is just a passing note)
EXT_GATE = {"7": [10], "maj7": [11], "m7": [10], "6": [9], "m6": [9], "9": [10, 2]}


# --------------------------------------------- harmonic color (miditrain-6)
# Ported from MidiTrain Repos/miditrain-6: harmonic_regime_detector.py
# (INTERVAL_ANGLES_DISSONANCE, _get_hue_sat) + export_etme_data.py
# (PC_TO_INTERVAL, calculate_weighted_chord_color). Pitch classes (absolute,
# C = "1") sit on the dissonance circle; the mass-weighted vector centroid
# gives hue = angle, saturation = magnitude.
INTERVAL_ANGLES_DISSONANCE = {
    "1": 0, "b2": 180, "2": 120, "b3": 270, "3": 60, "4": 330,
    "#4": 210, "5": 30, "b6": 300, "6": 90, "b7": 240, "7": 150,
}
INTERVAL_ANGLES_FIFTHS = {
    "1": 0, "5": 30, "2": 60, "6": 90, "3": 120, "7": 150,
    "#4": 180, "b2": 210, "b6": 240, "b3": 270, "b7": 300, "4": 330,
}
PC_TO_INTERVAL = {0: "1", 1: "b2", 2: "2", 3: "b3", 4: "3", 5: "4",
                  6: "#4", 7: "5", 8: "b6", 9: "6", 10: "b7", 11: "7"}


def pc_angle_xy(w, angle_map="dissonance"):
    """12-bin pitch-class weights -> unit-ish centroid (x, y) on the
    interval circle (miditrain-6 chord color)."""
    angles = INTERVAL_ANGLES_FIFTHS if angle_map == "fifths" else INTERVAL_ANGLES_DISSONANCE
    total = float(w.sum())
    if total <= 0:
        return 0.0, 0.0
    x = sum(w[pc] * np.cos(np.radians(angles[PC_TO_INTERVAL[pc]])) for pc in range(12))
    y = sum(w[pc] * np.sin(np.radians(angles[PC_TO_INTERVAL[pc]])) for pc in range(12))
    return x / total, y / total


def xy_to_hue_sat(x, y):
    """centroid -> (hue deg, saturation 0-100), per miditrain-6 _get_hue_sat"""
    deg = np.degrees(np.arctan2(y, x))
    hue = deg if deg >= 0 else deg + 360
    sat = min(np.hypot(x, y) * 100.0, 100.0)
    return float(hue), float(sat)


def extract_bass_line(notes):
    """Offline bar-bass extraction (the 'bass note surfacer').

    A bar-defining bass is a low-register note that is long-held, loud,
    and low (ground truth 2026-07-14: bar basses like E2 held 2.3s or the
    vel-75 D#3 stand out; quick arpeggio passing notes do not). Each bass
    strike is a harmonic downbeat where the chord is re-evaluated —
    even a re-strike of the same pitch (the theme's C#m bars start on a
    re-struck E2).
    Returns [(t, pitch), ...]
    """
    reg = CH.get("bass_register", 60)
    theta = CH.get("bass_strength_min", 1.6)
    spacing = CH.get("bass_min_spacing", 0.85)
    bars = []
    for on, off, p, v in notes:
        if p >= reg:
            continue
        strength = min(off - on, 1.5) + 1.2 * (v / 127.0) + (60 - p) / 20.0
        if strength < theta:
            continue
        if bars and on - bars[-1][0] < spacing:
            # within the same bar window: a lower comparable note wins
            if p < bars[-1][1] and strength >= bars[-1][2] - 0.3:
                bars[-1] = (bars[-1][0], p, strength)
            continue
        bars.append((on, p, strength))
    return [(t, p) for t, p, s in bars]


def extract_apex_events(notes):
    """Melodic apex strikes: where no bass exists (the opening sweeps),
    harmony changes at the top of each arpeggio wave."""
    seq = [(n[0], n[2]) for n in notes]
    apexes = []
    for on, p in seq:
        if p < CH.get("apex_min_pitch", 72):
            continue
        if any(q > p for t2, q in seq if on - 0.55 <= t2 <= on + 0.55 and t2 != on):
            continue
        if apexes and on - apexes[-1] < 0.85:
            continue
        apexes.append(on)
    return apexes


def chord_strike_events(notes, window=0.09, min_notes=3):
    """Times where >= min_notes are struck near-simultaneously — a struck
    chord is a strong indicator the harmony just changed."""
    ots = sorted(n[0] for n in notes)
    events = []
    i = 0
    while i < len(ots):
        j = i
        while j + 1 < len(ots) and ots[j + 1] - ots[i] <= window:
            j += 1
        if j - i + 1 >= min_notes:
            events.append(ots[j])
        i = j + 1
    return events


def score_pcs(w, bass_p):
    """Template-match a pitch-class weight vector -> (label, score)."""
    total = w.sum()
    if total <= 0:
        return None, 0.0
    wn = w / total
    bass_pc = bass_p % 12 if bass_p < 128 else None
    best, best_s = None, -9.0
    scores = {}
    for r in range(12):
        if w[r] < 0.12 * w.max() and r != bass_pc:
            continue  # a root must audibly sound (the bass anchor always may)
        for qual, tpl in CHORD_TPL.items():
            if qual in EXT_GATE and any(
                    wn[(r + iv) % 12] < CH.get("extension_min_share", 0.10)
                    for iv in EXT_GATE[qual]):
                continue
            imp_sum = sum(i[1] for i in tpl)
            hit = sum(imp * wn[(r + iv) % 12] for iv, imp in tpl)
            in_pcs = {(r + iv) % 12 for iv, _ in tpl}
            miss = sum(wn[p] for p in range(12) if p not in in_pcs)
            s = (hit / imp_sum * 2.2 - 0.55 * miss
                 - CH.get("complexity_penalty", 0.015) * (len(tpl) - 3)
                 + CH.get("root_presence_bonus", 0.30) * wn[r]
                 - CH.get("quality_penalties", {}).get(qual, QUALITY_PENALTY.get(qual, 0.0)))
            if bass_pc is not None:
                bass_iv = (bass_pc - r) % 12
                if bass_iv == 0:
                    s += CH.get("bass_root_bonus", 0.10)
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


def compute_chords(notes, fps=None, debug=False):
    """Downbeat-quantized, weight-biased harmony timeline (see SPEC.md).

    The timeline is partitioned at harmonic downbeats — bar-bass strikes,
    melodic apexes, struck chords (>=3 simultaneous notes). Each interval
    gets ONE chord, scored from the notes struck inside it:
        weight = (vel/127)^velocity_exponent          louder -> more
               x (1 + bonus * min(dur_in, cap)/cap)   longer -> more
    plus the still-ringing material carried across the boundary at
    carry_weight x exp(-age/3) — the decay concept: old harmony yields to
    new information but persists through quiet.
    Returns segments [(t0, t1, label, confidence)].
    """
    fps = fps or FPS
    onsets = np.array([n[0] for n in notes])
    strikes = chord_strike_events(notes, CH.get("chord_strike_window", 0.09),
                                  CH.get("chord_strike_min_notes", 3))
    bass_line = extract_bass_line(load_notes())   # raw (pre-pedal) durations
    downbeats = sorted(set(t for t, _ in bass_line) | set(extract_apex_events(notes)))
    bounds = [0.0]
    for b in sorted(set(downbeats) | set(strikes) | {DUR}):
        if b - bounds[-1] >= 0.25:
            bounds.append(b)
    bounds[-1] = DUR
    carry = CH.get("carry_weight", 0.35)
    vexp = CH["velocity_exponent"]
    dbon, dcap = CH["duration_bonus"], CH["duration_cap"]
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
            s = (v / 127.0) ** vexp * (1 + dbon * min(dur_in, dcap) / dcap)
            if p < CH["bass_split"]:
                s *= CH["bass_boost"]
            w[p % 12] += s
        w_in_total = w.sum()
        clo = np.searchsorted(onsets, b0 - 8.0)
        for on, off, p, v in notes[clo:lo]:           # ringing carry-over
            if off > b0 + 0.05:
                s = (v / 127.0) ** vexp * carry * np.exp(-(b0 - on) / 3.0)
                if p < CH["bass_split"]:
                    s *= CH["bass_boost"]
                w[p % 12] += s
        total = w.sum()
        if total < CH["min_total_weight"]:
            segs.append([b0, b1, None, 0.0])
            continue
        # bass anchor: the bar bass governing this interval
        bass_p = 128
        for t, p in bass_line:
            if t <= b0 + 0.15:
                bass_p = p
            else:
                break
        lbl, conf = score_pcs(w, bass_p)
        # leading silence: trim the label to where the music actually starts
        if w_in_total > 0 and first_on is not None and first_on - b0 > 0.35 and \
                not any(n[1] > b0 + 0.05 for n in notes[clo:lo]):
            segs.append([b0, first_on, None, 0.0])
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
    out = [tuple(s) for s in merged if s[2] is not None]
    if debug:
        nframes = int(DUR * fps)
        labels = [None] * nframes
        for t0, t1, lbl, c in out:
            for i in range(int(t0 * fps), min(int(t1 * fps), nframes)):
                labels[i] = lbl
        return out, bass_line, strikes, labels
    return out


def chord_segments_cached(notes_ext):
    """Chord analysis output, saved to disk so renders and the annotator
    reuse it. Invalidated automatically when the MIDI, take bounds, or any
    chord parameter changes."""
    st = os.stat(MIDI)
    key = hashlib.md5(json.dumps(
        [CH, START, END, st.st_size, int(st.st_mtime)],
        sort_keys=True).encode()).hexdigest()[:12]
    path = os.path.join(WORK, f"chords_{key}.json")
    if os.path.exists(path):
        return [tuple(s) for s in json.load(open(path))]
    segs = compute_chords(notes_ext)
    json.dump(segs, open(path, "w"))
    print(f"chord analysis saved -> {path}")
    return segs


def segment_colors(segs, notes):
    """Per-segment harmonic color centroid (x, y) using the same weighting
    as the chord engine (struck-in-span notes + attenuated carry-over)."""
    onsets = np.array([n[0] for n in notes])
    vexp = CH["velocity_exponent"]
    dbon, dcap = CH["duration_bonus"], CH["duration_cap"]
    carry = CH.get("carry_weight", 0.22)
    amap = CFG.get("chord_tint", {}).get("angle_map", "dissonance")
    out = []
    for t0, t1, lbl, conf in segs:
        lo = np.searchsorted(onsets, t0 - 1e-6)
        hi = np.searchsorted(onsets, t1 - 1e-6)
        w = np.zeros(12)
        for on, off, p, v in notes[lo:hi]:
            dur_in = max(min(off, t1) - on, 0.05)
            s = (v / 127.0) ** vexp * (1 + dbon * min(dur_in, dcap) / dcap)
            if p < CH["bass_split"]:
                s *= CH["bass_boost"]
            w[p % 12] += s
        clo = np.searchsorted(onsets, t0 - 8.0)
        for on, off, p, v in notes[clo:lo]:
            if off > t0 + 0.05:
                s = (v / 127.0) ** vexp * carry * np.exp(-(t0 - on) / 3.0)
                if p < CH["bass_split"]:
                    s *= CH["bass_boost"]
                w[p % 12] += s
        out.append(pc_angle_xy(w, amap))
    return out


def build_tint_track(segs, notes, nframes, fps):
    """Per-frame RGB tint (uint16) + alpha (uint16 0-256) from the chord
    segments, crossfaded in centroid space so hue drifts smoothly."""
    import colorsys
    TC = CFG.get("chord_tint", {})
    alpha_max = TC.get("alpha", 0.12)
    light = TC.get("lightness", 0.55)
    sat_scale = TC.get("sat_scale", 2.0)
    fade = TC.get("fade", 0.6)
    cols = segment_colors(segs, notes)
    xs = np.zeros(nframes)
    ys = np.zeros(nframes)
    on = np.zeros(nframes)
    for (t0, t1, lbl, conf), (x, y) in zip(segs, cols):
        f0, f1 = int(t0 * fps), min(int(t1 * fps), nframes)
        xs[f0:f1] = x
        ys[f0:f1] = y
        on[f0:f1] = 1.0
    # crossfade by smoothing all three tracks
    k = max(int(fade * fps) | 1, 3)
    kern = np.hanning(k)
    kern /= kern.sum()
    xs = np.convolve(xs, kern, mode="same")
    ys = np.convolve(ys, kern, mode="same")
    on = np.convolve(on, kern, mode="same")
    rgb = np.zeros((nframes, 3), np.uint16)
    alpha = np.zeros(nframes, np.uint16)
    for i in range(nframes):
        hue, sat = xy_to_hue_sat(xs[i], ys[i])
        s = min(1.0, sat / 100.0 * sat_scale)
        r, g, b = colorsys.hls_to_rgb(hue / 360.0, light, s)
        rgb[i] = (int(r * 255), int(g * 255), int(b * 255))
        alpha[i] = int(alpha_max * on[i] * 256)
    return rgb, alpha


# ---------------------------------------------------------------- audio env
def load_wave_env():
    w = wave.open(TAKE_MONO, "rb")
    sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    w.close()
    ncols = int(np.ceil(DUR * PXS))
    spc = sr / PXS
    peak = np.zeros(ncols, np.float32)
    rms = np.zeros(ncols, np.float32)
    for c in range(ncols):
        seg = x[int(c * spc):int((c + 1) * spc)]
        if len(seg):
            peak[c] = np.abs(seg).max()
            rms[c] = np.sqrt(np.mean(seg ** 2))
    peak = peak ** 0.65
    rms = rms ** 0.65
    peak /= max(peak.max(), 1e-6)
    rms /= max(rms.max(), 1e-6)
    return x, sr, peak, rms


# ---------------------------------------------------------------- strip
def build_strip(notes, peak, rms):
    pad_l, pad_r = PLAYHEAD_X, 2000
    ncols = len(peak)
    img = Image.new("RGBA", (pad_l + ncols + pad_r, STRIP_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    ps = sorted(n[2] for n in notes)
    pmin = ps[int(len(ps) * 0.02)] - 1
    pmax = ps[int(len(ps) * 0.99)] + 1
    span = pmax - pmin + 1
    nh = max(4, ROLL_H // span)

    def ny(p):
        p = min(max(p, pmin), pmax)
        return int(ROLL_H - (p - pmin + 1) / span * ROLL_H)

    for on, off, p, v in notes:
        x0 = pad_l + int(on * PXS)
        x1 = pad_l + max(int(off * PXS), int(on * PXS) + 4)
        y0 = ny(p)
        bright = 0.72 + 0.28 * (v / 127.0)
        col = AMBER if p < 60 else IVORY
        fill = (int(col[0] * bright), int(col[1] * bright), int(col[2] * bright), 230)
        d.rounded_rectangle([x0, y0, x1, y0 + nh - 1], radius=2, fill=fill,
                            outline=(25, 20, 12, 180), width=1)
    for c in range(ncols):
        x = pad_l + c
        hp = max(1, int(peak[c] * WAVE_HMAX))
        hr = max(1, int(rms[c] * WAVE_HMAX))
        d.line([x, WAVE_CY - hp, x, WAVE_CY + hp], fill=(GOLD[0], GOLD[1], GOLD[2], 125))
        d.line([x, WAVE_CY - hr, x, WAVE_CY + hr], fill=(236, 209, 152, 235))
    return np.array(img), pad_l, pmin, pmax, nh


# ---------------------------------------------------------------- overlays
def panel_gradient():
    """(hh, 1, 1) uint16 multiplier: the panel darkening is a pure black
    gradient, so it reduces to one integer multiply over the region."""
    hh = H - PANEL_Y0
    ramp_h = 90
    ramp = (np.sin(np.linspace(0, np.pi / 2, ramp_h)) ** 2) * 195
    hold = np.linspace(195, 215, hh - ramp_h)
    alpha = np.concatenate([ramp, hold])
    return (256 - alpha).astype(np.uint16)[:, None, None]


def blend_u16(dst, ov, y, x):
    """Integer alpha blend of RGBA ov onto RGB dst (uint16 math, ~2x the
    speed of the float path). Used for the large panel strip."""
    oh, ow = ov.shape[:2]
    y0, x0 = max(y, 0), max(x, 0)
    y1, x1 = min(y + oh, dst.shape[0]), min(x + ow, dst.shape[1])
    if y1 <= y0 or x1 <= x0:
        return
    sub = ov[y0 - y:y1 - y, x0 - x:x1 - x]
    a = sub[:, :, 3].astype(np.uint16)
    a = a + (a >> 7)  # 0..255 -> 0..256
    reg = dst[y0:y1, x0:x1]
    reg[:] = ((reg.astype(np.uint16) * (256 - a)[:, :, None]
               + sub[:, :, :3].astype(np.uint16) * a[:, :, None]) >> 8).astype(np.uint8)


def playhead_overlay():
    ww = 46
    ov = Image.new("RGBA", (ww, STRIP_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    cx = ww // 2
    for dx in range(-14, 15):
        a = int(120 * np.exp(-(dx * dx) / 30.0))
        d.line([cx + dx, 0, cx + dx, STRIP_H], fill=(GLOW[0], GLOW[1], GLOW[2], a))
    d.line([cx, 0, cx, STRIP_H], fill=(255, 252, 235, 200))
    return np.array(ov)


def text_block(lines):
    """lines: (text|('rule', width), font|None, fill, letterspace, gap_below)"""
    tmp = Image.new("RGBA", (8, 8))
    td = ImageDraw.Draw(tmp)
    sizes = []
    for text, font, fill, ls, gap in lines:
        if font is None:
            sizes.append((text, None, fill, gap, text[1], 13, 0))
            continue
        if ls:
            text = ls.join(list(text))
        bb = td.textbbox((0, 0), text, font=font)
        sizes.append((text, font, fill, gap, bb[2] - bb[0], bb[3] - bb[1], bb[1]))
    tw = max(s[4] for s in sizes)
    th = sum(s[5] + s[3] for s in sizes)
    img = Image.new("RGBA", (tw + 40, th + 40), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    y = 20
    for text, font, fill, gap, w_, h_, oy in sizes:
        x = (tw - w_) // 2 + 20
        if font is None:
            cy = y + 6
            d.line([x, cy, x + w_ // 2 - 16, cy], fill=fill, width=1)
            d.line([x + w_ // 2 + 16, cy, x + w_, cy], fill=fill, width=1)
            d.polygon([(x + w_ // 2, cy - 5), (x + w_ // 2 + 5, cy),
                       (x + w_ // 2, cy + 5), (x + w_ // 2 - 5, cy)], fill=fill)
            y += h_ + gap
            continue
        d.text((x + 2, y - oy + 2), text, font=font, fill=(0, 0, 0, 110))
        d.text((x, y - oy), text, font=font, fill=fill)
        y += h_ + gap
    sh = img.filter(ImageFilter.GaussianBlur(3))
    return np.array(Image.alpha_composite(sh, img))


# audience-friendly quality names; True = minor-family (lowercase root letter)
QUALITY_DISPLAY = {
    "":     ("major", False),
    "m":    ("minor", True),
    "dim":  ("diminished", True),
    "dim7": ("diminished 7", True),
    "m7b5": ("half-dim", True),
    "aug":  ("augmented", False),
    "sus2": ("sus2", False),
    "sus4": ("sus4", False),
    "7":    ("7", False),
    "9":    ("9", False),
    "maj7": ("major 7", False),
    "m7":   ("minor 7", True),
    "6":    ("major 6", False),
    "m6":   ("minor 6", True),
}


def chord_label_img(label, size=58):
    """Chord name: Didot root + Apple Symbols accidental + spelled-out quality
    ("E major", "c♯ minor 7", "B7"). Lowercase root = minor-family."""
    main = ImageFont.truetype(F + "Didot.ttc", size, index=0)
    qual = ImageFont.truetype(F + "Didot.ttc", int(size * 0.55), index=1)
    acc = ImageFont.truetype(SYMBOLS_FONT, int(size * 0.72))
    root, rest, accid = label[0], label[1:], ""
    if rest.startswith("#"):
        accid, rest = "♯", rest[1:]
    quality, is_minor = QUALITY_DISPLAY.get(rest, (rest, False))
    segs = [(root.lower() if is_minor else root, main, 0)]
    if accid:
        segs.append((accid, acc, -int(size * 0.30)))
    if quality in ("7", "9"):  # dominants read best attached: "B7", "B9"
        segs.append((quality, qual, -int(size * 0.22), 2))
    elif quality:
        segs.append((quality, qual, 0, int(size * 0.28)))
    # baseline-anchored layout (anchor='ls'): dy raises accidentals/the 7
    segs = [(s[0], s[1], s[2], s[3] if len(s) > 3 else 2) for s in segs]
    widths = [font.getlength(text) for text, font, dy, gap in segs]
    total_w = int(sum(widths) + sum(s[3] for s in segs))
    img = Image.new("RGBA", (total_w + 44, size + 70), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    base = size + 30
    x = 22.0
    for (text, font, dy, gap), w_ in zip(segs, widths):
        x += gap
        d.text((x + 2, base + dy + 2), text, font=font, fill=(0, 0, 0, 120), anchor="ls")
        d.text((x, base + dy), text, font=font, fill=(*IVORY, 245), anchor="ls")
        x += w_
    sh = img.filter(ImageFilter.GaussianBlur(3))
    return np.array(Image.alpha_composite(sh, img))


def wrap(text, font, maxw):
    words = text.split()
    tmp = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    lines, cur = [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if tmp.textbbox((0, 0), t, font=font)[2] > maxw and cur:
            lines.append(cur)
            cur = w_
        else:
            cur = t
    lines.append(cur)
    return lines


# ---------------------------------------------------------------- quotes
def quote_times(x, sr, n):
    """the n quietest well-separated moments -> quote placements"""
    hop = int(sr * 0.1)
    nfr = len(x) // hop
    rms = np.sqrt(np.mean(x[:nfr * hop].reshape(nfr, hop) ** 2, axis=1))
    k = 30
    kern = np.hanning(k * 2 + 1)
    kern /= kern.sum()
    sm = np.convolve(rms, kern, mode="same")
    t_ax = np.arange(nfr) * 0.1
    lo, hi = CFG["quote_window"]
    mask = (t_ax > lo) & (t_ax < hi)
    chosen = []
    for i in np.argsort(sm):
        if not mask[i]:
            continue
        ti = t_ax[i]
        if all(abs(ti - c) > CFG["quote_min_spacing"] for c in chosen):
            chosen.append(ti)
        if len(chosen) == n:
            break
    return sorted(chosen)


# ---------------------------------------------------------------- ken burns
def kb_params(t):
    z = KB["zoom_mid"] + KB["zoom_amp"] * np.sin(2 * np.pi * t / KB["zoom_period"] - np.pi / 2)
    mx = PLAYHEAD_X * (1 - 1 / z)
    my = (H / 2) * (1 - 1 / z)
    cx = W / 2 + mx * (KB["pan_x_bias"] + 0.5 * np.sin(2 * np.pi * t / KB["pan_x_period"]))
    cy = H / 2 + my * (KB["pan_y_bias"] + 0.5 * np.sin(2 * np.pi * t / KB["pan_y_period"] + 0.8))
    cx = min(max(cx, W / 2 - mx), W / 2 + mx)
    cy = min(max(cy, H / 2 - my), H / 2 + my)
    return z, cx, cy


# ---------------------------------------------------------------- blending
def blend(dst, ov, y, x, fade=1.0):
    oh, ow = ov.shape[:2]
    y0, x0 = max(y, 0), max(x, 0)
    y1, x1 = min(y + oh, dst.shape[0]), min(x + ow, dst.shape[1])
    if y1 <= y0 or x1 <= x0:
        return
    sub = ov[y0 - y:y1 - y, x0 - x:x1 - x]
    a = sub[:, :, 3:4].astype(np.float32) / 255.0 * fade
    reg = dst[y0:y1, x0:x1]
    reg[:] = (reg * (1 - a) + sub[:, :, :3].astype(np.float32) * a).astype(np.uint8)


def fade_env(t, t0, t1, fin, fout):
    if t < t0 or t > t1:
        return 0.0
    return float(min(1.0, (t - t0) / fin if fin else 1.0,
                     (t1 - t) / fout if fout else 1.0))


# ---------------------------------------------------------------- main
def main(mode):
    ensure_audio()
    notes = load_notes()
    print(f"take notes: {len(notes)}, first onset {notes[0][0]:.2f}s")
    chord_segs = []
    if CH["enabled"]:
        chord_segs = chord_segments_cached(pedal_extend(notes, load_pedal()))
        print(f"chords: {len(chord_segs)} segments")
    if mode == "chords":
        for s0, s1, lbl, c in chord_segs:
            print(f"{s0:7.2f} - {s1:7.2f}  {lbl:8s} conf {c:.2f}")
        return
    x, sr, peak, rms = load_wave_env()
    strip, pad_l, pmin, pmax, nh = build_strip(notes, peak, rms)
    grad = panel_gradient()
    ph = playhead_overlay()
    chord_imgs = {lbl: chord_label_img(lbl) for lbl in {s[2] for s in chord_segs}}
    tint_rgb = tint_alpha = None
    if chord_segs and CFG.get("chord_tint", {}).get("enabled", False):
        tint_rgb, tint_alpha = build_tint_track(
            chord_segs, pedal_extend(notes, load_pedal()), NF, FPS)
        print("chord tint track built")

    qt = quote_times(x, sr, len(CFG["quotes"]))
    print("quote times:", [f"{int(t//60)}:{t%60:04.1f}" for t in qt])

    didot = ImageFont.truetype(F + "Didot.ttc", 76, index=0)
    didot_b = ImageFont.truetype(F + "Didot.ttc", 44, index=1)
    didot_small = ImageFont.truetype(F + "Didot.ttc", 30, index=0)
    q_font = ImageFont.truetype(F + "Cochin.ttc", 46, index=2)
    q_attr = ImageFont.truetype(F + "Didot.ttc", 30, index=0)
    snell = ImageFont.truetype(F + "SnellRoundhand.ttc", 130, index=1)

    T = CFG["title"]
    title_img = text_block([
        (T["heading"], didot, (*IVORY, 255), " ", 22),
        (("rule", 460), None, (*GOLD, 220), None, 20),
        (T["subheading"], didot_b, (*IVORY, 235), None, 18),
        (T["credit"], didot_small, (215, 205, 180, 200), None, 0),
    ])
    E = CFG["end_card"]
    fin_img = text_block([
        (E["script"], snell, (*IVORY, 255), None, 26),
        (E["caption"], didot_small, (*GOLD, 220), None, 0),
    ])
    quote_imgs = []
    for q in CFG["quotes"]:
        lines = [(ln, q_font, (*IVORY, 240), None, 10) for ln in wrap("“" + q + "”", q_font, 1150)]
        lines.append(("— Claude Debussy", q_attr, (*GOLD, 225), None, 0))
        quote_imgs.append(text_block(lines))

    onsets = np.array([n[0] for n in notes])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    vig16 = ((1.0 - 0.10 * np.clip(r - 0.55, 0, 1) ** 2) * 256).astype(np.uint16)[:, :, None]
    qhold = CFG["quote_hold"] / 2
    end_start = DUR - E["start_before_end"]

    def render_frame(fr_rgb, t):
        img = Image.fromarray(fr_rgb)
        z, cx, cy = kb_params(t)
        hw, hh = (W / 2) / z, (H / 2) / z
        # bilinear: 2x faster than bicubic, indistinguishable at 1.01-1.09x
        img = img.resize((W, H), Image.BILINEAR, box=(cx - hw, cy - hh, cx + hw, cy + hh))
        frame = np.asarray(img).copy()
        # fused vignette + harmonic tint (miditrain-6): one multiply pass
        a = 0
        if tint_alpha is not None:
            fi = min(int(t * FPS), NF - 1)
            a = int(tint_alpha[fi])
        if a > 0:
            m = (vig16 * (256 - a)) >> 8
            add = ((tint_rgb[fi].astype(np.uint32) * a) >> 8).astype(np.uint16)
            frame[:] = (((frame.astype(np.uint16) * m) >> 8) + add[None, None, :]
                        ).clip(0, 255).astype(np.uint8)
        else:
            frame[:] = ((frame.astype(np.uint16) * vig16) >> 8).astype(np.uint8)
        reg = frame[PANEL_Y0:]
        reg[:] = ((reg.astype(np.uint16) * grad) >> 8).astype(np.uint8)
        off = int(round(t * PXS))
        win = strip[:, off:off + W].copy()
        win[:, :PLAYHEAD_X, 3] = (win[:, :PLAYHEAD_X, 3].astype(np.uint16) * 168 >> 8).astype(np.uint8)
        blend_u16(frame, win, STRIP_Y, 0)
        lo = np.searchsorted(onsets, t - 12.0)
        hi = np.searchsorted(onsets, t + 0.05)
        act = [n for n in notes[lo:hi] if n[0] <= t <= n[1] + 0.12]
        if act:
            ov = Image.new("RGBA", (W, STRIP_H), (0, 0, 0, 0))
            d = ImageDraw.Draw(ov)
            for on, offn, p, v in act:
                x0 = PLAYHEAD_X + int((on - t) * PXS)
                x1 = PLAYHEAD_X + max(int((offn - t) * PXS), int((on - t) * PXS) + 4)
                y0 = int(ROLL_H - (min(max(p, pmin), pmax) - pmin + 1) / (pmax - pmin + 1) * ROLL_H)
                for ex, al in [(5, 38), (3, 70), (1, 130), (0, 215)]:
                    d.rounded_rectangle([x0 - ex, y0 - ex, x1 + ex, y0 + nh - 1 + ex],
                                        radius=2 + ex, fill=(*GLOW, al))
            blend(frame, np.array(ov), STRIP_Y, 0)
        blend(frame, ph, STRIP_Y, PLAYHEAD_X - ph.shape[1] // 2)
        for s0, s1, lbl, conf in chord_segs:
            if t < s0 - 0.3 or t > s1 + 0.3:
                continue
            # sequential fades: old label fully out before the new one enters
            fc = fade_env(t, s0 + 0.13, s1 + 0.12, 0.12, 0.12)
            if fc > 0:
                ci = chord_imgs[lbl]
                blend(frame, ci, PANEL_Y0 - 32, PLAYHEAD_X - ci.shape[1] // 2,
                      fc * min(1.0, 0.45 + conf * 0.8))
        ft = fade_env(t, T["visible"][0], T["visible"][1], 1.4, 1.6)
        if ft > 0:
            blend(frame, title_img, 150, (W - title_img.shape[1]) // 2, ft)
        for qi, qtime in enumerate(qt):
            fq = fade_env(t, qtime - qhold, qtime + qhold, 1.6, 1.6)
            if fq > 0:
                blend(frame, quote_imgs[qi], 170, (W - quote_imgs[qi].shape[1]) // 2, fq * 0.96)
        fe = fade_env(t, end_start, DUR, 2.2, 0.001)
        if fe > 0:
            frame[:] = (frame * (1.0 - 0.55 * fe)).astype(np.uint8)
            blend(frame, fin_img, 380, (W - fin_img.shape[1]) // 2, fe)
        fade = 1.0
        if t < CFG["video_fade_in"]:
            fade = t / CFG["video_fade_in"]
        elif t > DUR - CFG["video_fade_out"]:
            fade = max(0.0, (DUR - t) / CFG["video_fade_out"])
        if fade < 1.0:
            frame[:] = (frame * fade).astype(np.uint8)
        return frame

    if mode == "stills":
        for t in CFG["still_times"]:
            p = subprocess.run(
                ["ffmpeg", "-v", "error", "-ss", str(START + t), "-i", SRC,
                 "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                capture_output=True)
            fr = np.frombuffer(p.stdout[:W * H * 3], np.uint8).reshape(H, W, 3)
            out_p = os.path.join(WORK, f"still_{t:06.1f}.png")
            Image.fromarray(render_frame(fr, t)).save(out_p)
            print("wrote", out_p)
        return

    # ---------------- full render: parallel chunks unless this IS a chunk
    workers = ARGS.workers or CFG.get("render_workers", 10)
    if ARGS.chunk is None and workers > 1:
        per = -(-NF // workers)
        procs, parts = [], []
        for i in range(workers):
            f0, f1 = i * per, min((i + 1) * per, NF)
            if f0 >= f1:
                break
            part = os.path.join(WORK, f"chunk_{i:02d}.mp4")
            parts.append(part)
            procs.append(subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "full",
                 "--config", ARGS.config, "--workers", "1",
                 "--chunk", f"{f0}:{f1}", "--chunk-out", part],
                stdout=subprocess.DEVNULL if i else None))
        t0 = time.time()
        for p in procs:
            if p.wait() != 0:
                raise RuntimeError("chunk renderer failed")
        lst = os.path.join(WORK, "chunks.txt")
        open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                        "-i", lst, "-i", TAKE_AUDIO, "-map", "0:v", "-map", "1:a",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest",
                        "-movflags", "+faststart", OUT], check=True)
        for p in parts:
            os.remove(p)
        os.remove(lst)
        print(f"done: {NF} frames in {(time.time()-t0)/60:.1f} min "
              f"({workers} workers) -> {OUT}")
        return

    f0, f1 = (map(int, ARGS.chunk.split(":"))) if ARGS.chunk else (0, NF)
    f0, f1 = int(f0), int(f1)
    n_target = f1 - f0
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-ss", str(START + f0 / FPS), "-i", SRC,
         "-t", str(n_target / FPS + 0.5),
         "-vf", f"fps={FPS}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=W * H * 3 * 4)
    if ARGS.chunk:
        enc_out = ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                   "-pix_fmt", "yuv420p", "-threads", "2", ARGS.chunk_out]
        enc_in = []
    else:
        enc_in = ["-i", TAKE_AUDIO, "-map", "0:v", "-map", "1:a"]
        enc_out = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                   "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k",
                   "-shortest", "-movflags", "+faststart", OUT]
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-"] + enc_in + enc_out,
        stdin=subprocess.PIPE)
    t0 = time.time()
    n = 0
    while n < n_target:
        buf = dec.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        out = render_frame(np.frombuffer(buf, np.uint8).reshape(H, W, 3), (f0 + n) / FPS)
        enc.stdin.write(out.tobytes())
        n += 1
        if n % 600 == 0:
            el = time.time() - t0
            print(f"{f0+n}/{NF} frames  {n/el:.1f} fps  eta {(n_target-n)/(n/el)/60:.1f} min", flush=True)
    enc.stdin.close()
    # close the pipe BEFORE reaping: a decoder blocked in write() ignores
    # SIGTERM and wait() deadlocks (learned the hard way)
    dec.stdout.close()
    dec.kill()
    dec.wait()
    enc.wait()
    print(f"done: {n} frames -> {ARGS.chunk_out or OUT}")


if __name__ == "__main__":
    main(ARGS.mode)
