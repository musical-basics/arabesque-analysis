"""
Scrolling sheet-music panel — the DreamPlay-Composer "ScrollView" mechanism,
ported offline (see DreamPlay-Composer-3/components/score/ScrollView.tsx).

Mechanism (same as the app):
  1. The score is engraved as ONE endless horizontal system (Verovio,
     breaks=none) — a long strip image.
  2. Score events (note onsets with their pitch sets + notehead x positions)
     are aligned to the performance MIDI to produce ANCHORS: (perf_time -> x).
     The app does this interactively (AutoMapperV5 echolocation); offline we
     get the same table with monotonic DTW over pitch-set similarity.
  3. Per frame, x(t) is interpolated between anchors and the strip is scrolled
     so x(t) sits under a fixed playhead — the app's `isLocked` smooth-scroll,
     reproduced here by smoothing x(t) with a short window.
  4. Noteheads whose event is sounding get a glow (the app's highlight/glow
     effect).

Artifacts (idempotent, keyed on inputs) in workdir:
    score_strip.png   ivory-on-transparent engraved strip
    score_sync.json   anchors + per-event notehead positions for the glow

All tunables live in config.json under "score".
"""
import os, re, json, io, hashlib
import numpy as np
from PIL import Image

import render as R

SC = dict({
    "musicxml": None,             # required
    "height": 230,                # strip raster height (px in the video)
    "width": 760,                 # panel window width (px)
    "margin_right": 30,
    "margin_top": 30,
    "playhead_frac": 0.38,        # ScrollView cursorPosition
    "feather": 48,                # edge fade (px) — blends panel into video
    "opacity": 0.94,              # overall panel opacity
    "scrim_alpha": 0.52,          # dark backing behind the notes
    "scroll_smooth": 0.8,         # s — smooth-scroll catch-up window
    "duck_alpha": 0.10,           # panel alpha while title/quote/end shows
    "glow_sec": 0.8,              # max glow hold per event
}, **R.CFG.get("score", {}))

STRIP_PNG = os.path.join(R.WORK, "score_strip.png")
SYNC_JSON = os.path.join(R.WORK, "score_sync.json")


# ------------------------------------------------------------ engraving
def _strip_bpm_marks(svg):
    """Remove tempo marks whose text is numeric (recorded rubato BPM map);
    verbal marks like 'Andantino con moto' stay."""
    out = []
    i = 0
    while True:
        m = re.compile(r'<g [^>]*class="tempo"[^>]*>').search(svg, i)
        if not m:
            out.append(svg[i:])
            break
        depth, j = 1, m.end()
        while depth:
            nxt = re.compile(r'<g [^>]*>|</g>').search(svg, j)
            depth += 1 if nxt.group(0) != "</g>" else -1
            j = nxt.end()
        body = svg[m.start():j]
        text = "".join(re.findall(r'>([^<>]+)<', body))
        out.append(svg[i:m.start()])
        if not any(c.isdigit() for c in text):
            out.append(body)
        i = j
    return "".join(out)


def _engrave():
    """Verovio: MusicXML -> single-system SVG + timemap + note positions."""
    import verovio
    verovio.enableLog(verovio.LOG_OFF)
    tk = verovio.toolkit()
    tk.setOptions({
        "breaks": "none", "header": "none", "footer": "none",
        "adjustPageWidth": True, "adjustPageHeight": True,
        "pageMarginTop": 30, "pageMarginBottom": 30,
        "pageMarginLeft": 20, "pageMarginRight": 20,
        "svgViewBox": True,
    })
    if not tk.loadFile(SC["musicxml"]):
        raise RuntimeError(f"verovio could not load {SC['musicxml']}")
    svg = _strip_bpm_marks(tk.renderToSVG(1))
    vb = re.search(r'<svg viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    vb_w, vb_h = float(vb.group(1)), float(vb.group(2))

    tm = tk.renderToTimemap()
    tm = json.loads(tm) if isinstance(tm, str) else tm

    # notehead positions: logical units are outer-viewBox x10, offset by the
    # page-margin translate
    mm = re.search(r'class="page-margin" transform="translate\((-?[\d.]+), (-?[\d.]+)\)"', svg)
    mx, my = float(mm.group(1)), float(mm.group(2))
    pos = {}
    for m in re.finditer(
            r'<g id="([^"]+)" class="note">.*?translate\((-?[\d.]+), (-?[\d.]+)\)',
            svg, re.S):
        pos[m.group(1)] = ((mx + float(m.group(2))) / 10.0,
                           (my + float(m.group(3))) / 10.0)

    events = []   # [{ms, pitches, xy:[(x,y)...]}] in outer-viewBox units
    for e in tm:
        ids = [i for i in e.get("on", []) if i in pos]
        if not ids:
            continue
        pitches = set()
        for i in ids:
            v = tk.getMIDIValuesForElement(i)
            v = json.loads(v) if isinstance(v, str) else v
            if v and v.get("pitch"):
                pitches.add(int(v["pitch"]))
        if pitches:
            events.append({"ms": e["tstamp"], "pitches": sorted(pitches),
                           "xy": [pos[i] for i in ids]})
    events.sort(key=lambda e: e["ms"])
    return svg, vb_w, vb_h, events


def _rasterize(svg, vb_h):
    """SVG -> ivory-on-transparent RGBA strip at SC.height px tall."""
    import resvg_py
    zoom = SC["height"] / vb_h
    png = resvg_py.svg_to_bytes(svg_string=svg, zoom=zoom)
    img = Image.open(io.BytesIO(bytes(png))).convert("RGBA")
    arr = np.array(img)
    a = arr[:, :, 3]
    arr[:, :, 0] = R.IVORY[0]
    arr[:, :, 1] = R.IVORY[1]
    arr[:, :, 2] = R.IVORY[2]
    arr[:, :, 3] = a
    return arr, zoom


# ------------------------------------------------------------ alignment
def _cluster_perf(notes, gap=0.045):
    """Performance MIDI -> onset clusters [(t, pitch-set)] (quasi-chords)."""
    ev = []
    for on, off, p, v in sorted(notes):
        if ev and on - ev[-1][0] <= gap:
            ev[-1][1].add(p)
        else:
            ev.append([on, {p}])
    return ev


def _bitmask(pitches):
    m = 0
    for p in pitches:
        m |= 1 << p
    return m


def align(events, notes):
    """Monotonic DTW: score events <-> performance clusters -> anchors.

    Substitution cost = 1 - Dice(pitch sets); skipping a score event is
    slightly dearer than skipping a perf cluster (the transcription contains
    spurious extra onsets, the score does not).
    Returns (anchors [(t, x_units)], matched [(event_idx, t, dice)]).
    """
    perf = _cluster_perf(notes)
    S = [_bitmask(e["pitches"]) for e in events]
    P = [_bitmask(p) for _, p in perf]
    ns, np_ = len(S), len(P)
    GAP_S, GAP_P = 0.60, 0.45
    INF = 1e18
    prev = [INF] * (np_ + 1)
    prev[0] = 0.0
    for j in range(1, np_ + 1):
        prev[j] = prev[j - 1] + GAP_P
    back = np.zeros((ns + 1, np_ + 1), np.uint8)  # 1=diag 2=skipS 3=skipP
    back[0, 1:] = 3
    for i in range(1, ns + 1):
        cur = [INF] * (np_ + 1)
        cur[0] = prev[0] + GAP_S
        back[i, 0] = 2
        si = S[i - 1]
        cs = bin(si).count("1")
        for j in range(1, np_ + 1):
            inter = bin(si & P[j - 1]).count("1")
            sub = 1.0 - 2.0 * inter / (cs + bin(P[j - 1]).count("1"))
            d = prev[j - 1] + sub
            u = prev[j] + GAP_S
            l = cur[j - 1] + GAP_P
            if d <= u and d <= l:
                cur[j] = d
                back[i, j] = 1
            elif u <= l:
                cur[j] = u
                back[i, j] = 2
            else:
                cur[j] = l
                back[i, j] = 3
        prev = cur
    # backtrack
    pairs = []
    i, j = ns, np_
    while i > 0 or j > 0:
        b = back[i, j]
        if b == 1:
            inter = bin(S[i - 1] & P[j - 1]).count("1")
            dice = 2.0 * inter / (bin(S[i - 1]).count("1") + bin(P[j - 1]).count("1"))
            pairs.append((i - 1, j - 1, dice))
            i, j = i - 1, j - 1
        elif b == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()

    anchors, matched = [], []
    last_t, last_x = -1e9, -1e9
    for si, pj, dice in pairs:
        if dice < 0.45:
            continue
        t = perf[pj][0]
        x = min(p[0] for p in events[si]["xy"])
        if t > last_t + 1e-3 and x > last_x + 1e-6:
            anchors.append((t, x))
            matched.append((si, t, dice))
            last_t, last_x = t, x
    frac = len(matched) / max(len(events), 1)
    print(f"score align: {len(matched)}/{len(events)} events anchored "
          f"({frac:.0%}), span {anchors[0][0]:.1f}s - {anchors[-1][0]:.1f}s")
    if frac < 0.5:
        raise RuntimeError("score/MIDI alignment too weak — check inputs")
    return anchors, matched


# ------------------------------------------------------------ artifacts
def _cache_key():
    st = os.stat(SC["musicxml"])
    stm = os.stat(R.MIDI)
    geo = [2, SC["height"], R.START, R.END, st.st_size, int(st.st_mtime),
           stm.st_size, int(stm.st_mtime)]  # leading int = builder version
    return hashlib.md5(json.dumps(geo).encode()).hexdigest()[:12]


def build_assets():
    """Idempotent: returns (strip RGBA ndarray, sync dict)."""
    key = _cache_key()
    if os.path.exists(STRIP_PNG) and os.path.exists(SYNC_JSON):
        sync = json.load(open(SYNC_JSON))
        if sync.get("key") == key:
            return np.array(Image.open(STRIP_PNG)), sync
    print("building score strip + alignment ...")
    svg, vb_w, vb_h, events = _engrave()
    strip, zoom = _rasterize(svg, vb_h)
    notes = R.load_notes()
    anchors, matched = align(events, notes)
    # everything below in raster px
    glow = []
    for k, (si, t, dice) in enumerate(matched):
        t1 = matched[k + 1][1] if k + 1 < len(matched) else t + SC["glow_sec"]
        glow.append({"t0": round(t, 3),
                     "t1": round(min(t + SC["glow_sec"], t1 + 0.15), 3),
                     "xy": [[round(x * zoom, 1), round(y * zoom, 1)]
                            for x, y in events[si]["xy"]]})
    sync = {"key": key, "zoom": zoom,
            "strip_w": strip.shape[1], "strip_h": strip.shape[0],
            "anchors": [[round(t, 3), round(x * zoom, 2)] for t, x in anchors],
            "glow": glow}
    Image.fromarray(strip).save(STRIP_PNG)
    json.dump(sync, open(SYNC_JSON, "w"))
    print(f"score strip {strip.shape[1]}x{strip.shape[0]} -> {STRIP_PNG}")
    return strip, sync


# ------------------------------------------------------------ panel
def _feather_mask(w, h, f):
    def ramp(n):
        r = np.ones(n, np.float32)
        e = np.sin(np.linspace(0, np.pi / 2, min(f, n // 2))) ** 2
        r[:len(e)] = e
        r[-len(e):] = np.minimum(r[-len(e):], e[::-1])
        return r
    return np.outer(ramp(h), ramp(w))


def _glow_sprite(rad=13):
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1].astype(np.float32)
    d2 = (xx ** 2 + yy ** 2) / (rad * rad)
    a = np.clip(np.exp(-2.6 * d2) - np.exp(-2.6), 0, 1)
    spr = np.zeros((2 * rad + 1, 2 * rad + 1, 4), np.float32)
    spr[:, :, 0], spr[:, :, 1], spr[:, :, 2] = R.GLOW
    spr[:, :, 3] = a * 190
    return spr


def _over(dst, src, y, x):
    """RGBA 'over' composite of float sprite src onto uint8 RGBA dst."""
    h, w = src.shape[:2]
    y0, x0 = max(y, 0), max(x, 0)
    y1, x1 = min(y + h, dst.shape[0]), min(x + w, dst.shape[1])
    if y1 <= y0 or x1 <= x0:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    d = dst[y0:y1, x0:x1].astype(np.float32)
    sa = s[:, :, 3:4] / 255.0
    da = d[:, :, 3:4] / 255.0
    oa = sa + da * (1 - sa)
    rgb = (s[:, :, :3] * sa + d[:, :, :3] * da * (1 - sa)) / np.maximum(oa, 1e-4)
    dst[y0:y1, x0:x1, :3] = rgb.astype(np.uint8)
    dst[y0:y1, x0:x1, 3] = (oa[:, :, 0] * 255).astype(np.uint8)


class ScorePanel:
    """Per-frame scrolling score compositor (built once per process)."""

    def __init__(self, nframes, fps):
        strip, sync = build_assets()
        self.w, self.h = SC["width"], sync["strip_h"]
        self.x0 = R.W - SC["margin_right"] - self.w
        self.y0 = SC["margin_top"]
        pad = self.w
        self.strip = np.zeros((self.h, strip.shape[1] + 2 * pad, 4), np.uint8)
        self.strip[:, pad:pad + strip.shape[1]] = strip
        self.pad = pad

        # ScrollView smooth-scroll: interp anchors, smooth, keep monotonic
        a = np.array(sync["anchors"], np.float32)
        t = np.arange(nframes, dtype=np.float32) / fps
        x = np.interp(t, a[:, 0], a[:, 1])
        k = max(int(SC["scroll_smooth"] * fps) | 1, 3)
        kern = np.hanning(k).astype(np.float32)
        kern /= kern.sum()
        xp = np.pad(x, k // 2, mode="edge")
        x = np.convolve(xp, kern, mode="valid")
        x = np.maximum.accumulate(x)
        self.px = self.w * SC["playhead_frac"]
        self.off = (x - self.px + pad).astype(np.int32)

        self.glow = sync["glow"]
        self.gt0 = np.array([g["t0"] for g in self.glow], np.float32)
        self.sprite = _glow_sprite(max(10, round(13 * SC["height"] / 230)))
        self.mask = _feather_mask(self.w, self.h, SC["feather"])
        scrim = np.zeros((self.h, self.w, 4), np.uint8)
        scrim[:, :, :3] = (12, 10, 8)
        scrim[:, :, 3] = (self.mask * SC["scrim_alpha"] * 255).astype(np.uint8)
        self.scrim = scrim
        self.ph = R.playhead_overlay()[:self.h]

    def draw(self, frame, t, fi, duck_env=0.0):
        """Composite the panel onto RGB frame at time t (frame index fi).
        duck_env 0..1 dims the panel while centered text is on screen."""
        alpha = SC["opacity"] * (1.0 - (1.0 - SC["duck_alpha"]) * duck_env)
        if alpha <= 0.01:
            return
        off = int(self.off[min(fi, len(self.off) - 1)])
        panel = self.scrim.copy()
        # glow under the noteheads (ScrollView highlight/glow effect)
        lo = np.searchsorted(self.gt0, t - 6.0)
        r = self.sprite.shape[0] // 2
        for g in self.glow[lo:lo + 64]:
            if g["t0"] > t:
                break
            if t > g["t1"]:
                continue
            fade = min(1.0, (g["t1"] - t) / 0.25)
            spr = self.sprite if fade >= 1.0 else self.sprite * [1, 1, 1, fade]
            for x, y in g["xy"]:
                sx = int(x) - off + self.pad
                if -r <= sx <= self.w + r:
                    _over(panel, spr, int(y) - r, sx - r)
        win = self.strip[:, off:off + self.w]
        _over(panel, win.astype(np.float32), 0, 0)
        # playhead at the fixed cursor position
        _over(panel, self.ph.astype(np.float32) * [1, 1, 1, 0.8], 0,
              int(self.px) - self.ph.shape[1] // 2)
        panel[:, :, 3] = (panel[:, :, 3] * self.mask).astype(np.uint8)
        R.blend(frame, panel, self.y0, self.x0, alpha)


if __name__ == "__main__":
    build_assets()
