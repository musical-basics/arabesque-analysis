"""
render_score.py — render.py plus the scrolling sheet-music panel
(score_scroll.py, the DreamPlay ScrollView mechanism) in the top-right
corner, feathered into the frame. Writes to config score.output_video so
the original render is never overwritten.

Usage:
  python render_score.py stills   # design-check PNGs (still_s_*.png) -> workdir
  python render_score.py full     # final MP4 -> score.output_video

Reuses every stage of render.py (audio, strip, chords, quotes, Ken Burns);
only the frame compositor differs — the score panel is drawn above the
chord labels and below the title/quote text, and ducks while centered
text is visible.
"""
import os, sys, time, argparse, subprocess
import numpy as np
from PIL import Image, ImageFont

import render as R
from score_scroll import ScorePanel, SC

ap = argparse.ArgumentParser()
ap.add_argument("mode", nargs="?", default="stills", choices=["stills", "full"])
ap.add_argument("--workers", type=int, default=None)
ap.add_argument("--chunk", default=None, help="internal: frame range f0:f1")
ap.add_argument("--chunk-out", default=None, help="internal: chunk output path")
ARGS = ap.parse_args()

OUT = SC["output_video"]
W, H, FPS, NF, DUR = R.W, R.H, R.FPS, R.NF, R.DUR
BW = R.CFG.get("video_bw", False)   # B&W base video: harmonic tint carries the color


def main(mode):
    R.ensure_audio()
    notes = R.load_notes()
    print(f"take notes: {len(notes)}, first onset {notes[0][0]:.2f}s")
    chord_segs = []
    if R.CH["enabled"]:
        chord_segs = R.chord_segments_cached(R.pedal_extend(notes, R.load_pedal()))
    x, sr, peak, rms = R.load_wave_env()
    strip, pad_l, pmin, pmax, nh = R.build_strip(notes, peak, rms)
    grad = R.panel_gradient()
    ph = R.playhead_overlay()
    chord_imgs = {lbl: R.chord_label_img(lbl) for lbl in {s[2] for s in chord_segs}}
    tint_rgb = tint_alpha = None
    if chord_segs and R.CFG.get("chord_tint", {}).get("enabled", False):
        tint_rgb, tint_alpha = R.build_tint_track(
            chord_segs, R.pedal_extend(notes, R.load_pedal()), NF, FPS)

    score = ScorePanel(NF, FPS)

    qt = R.quote_times(x, sr, len(R.CFG["quotes"]))
    print("quote times:", [f"{int(t//60)}:{t%60:04.1f}" for t in qt])

    F = R.F
    didot = ImageFont.truetype(F + "Didot.ttc", 76, index=0)
    didot_b = ImageFont.truetype(F + "Didot.ttc", 44, index=1)
    didot_small = ImageFont.truetype(F + "Didot.ttc", 30, index=0)
    QF = R.CFG.get("quote_font", {"path": F + "Cochin.ttc", "index": 2, "size": 46})
    q_font = ImageFont.truetype(QF["path"], QF.get("size", 46), index=QF.get("index", 0))
    q_attr = ImageFont.truetype(F + "Didot.ttc", 30, index=0)
    snell = ImageFont.truetype(F + "SnellRoundhand.ttc", 130, index=1)

    T = R.CFG["title"]
    title_img = R.text_block([
        (T["heading"], didot, (*R.IVORY, 255), " ", 22),
        (("rule", 460), None, (*R.GOLD, 220), None, 20),
        (T["subheading"], didot_b, (*R.IVORY, 235), None, 18),
        (T["credit"], didot_small, (215, 205, 180, 200), None, 0),
    ])
    E = R.CFG["end_card"]
    fin_img = R.text_block([
        (E["script"], snell, (*R.IVORY, 255), None, 26),
        (E["caption"], didot_small, (*R.GOLD, 220), None, 0),
    ])
    quote_imgs = []
    for q in R.CFG["quotes"]:
        lines = [(ln, q_font, (*R.IVORY, 240), None, 10)
                 for ln in R.wrap("“" + q + "”", q_font, 1150)]
        lines.append(("— Claude Debussy", q_attr, (*R.GOLD, 225), None, 0))
        quote_imgs.append(R.text_block(lines))

    onsets = np.array([n[0] for n in notes])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    vig16 = ((1.0 - 0.10 * np.clip(r - 0.55, 0, 1) ** 2) * 256).astype(np.uint16)[:, :, None]
    qhold = R.CFG["quote_hold"] / 2
    end_start = DUR - E["start_before_end"]
    PLAYHEAD_X, PANEL_Y0 = R.PLAYHEAD_X, R.PANEL_Y0
    STRIP_H, STRIP_Y, ROLL_H, PXS = R.STRIP_H, R.STRIP_Y, R.ROLL_H, R.PXS
    GLOW = R.GLOW

    def render_frame(fr_rgb, t):
        img = Image.fromarray(fr_rgb)
        z, cx, cy = R.kb_params(t)
        hw, hh = (W / 2) / z, (H / 2) / z
        img = img.resize((W, H), Image.BILINEAR, box=(cx - hw, cy - hh, cx + hw, cy + hh))
        frame = np.asarray(img).copy()
        if BW:
            g = ((frame[:, :, 0].astype(np.uint16) * 77
                  + frame[:, :, 1].astype(np.uint16) * 150
                  + frame[:, :, 2].astype(np.uint16) * 29) >> 8).astype(np.uint8)
            frame[:] = g[:, :, None]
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
        R.blend_u16(frame, win, STRIP_Y, 0)
        lo = np.searchsorted(onsets, t - 12.0)
        hi = np.searchsorted(onsets, t + 0.05)
        act = [n for n in notes[lo:hi] if n[0] <= t <= n[1] + 0.12]
        if act:
            from PIL import ImageDraw
            ov = Image.new("RGBA", (W, STRIP_H), (0, 0, 0, 0))
            d = ImageDraw.Draw(ov)
            for on, offn, p, v in act:
                x0 = PLAYHEAD_X + int((on - t) * PXS)
                x1 = PLAYHEAD_X + max(int((offn - t) * PXS), int((on - t) * PXS) + 4)
                y0 = int(ROLL_H - (min(max(p, pmin), pmax) - pmin + 1) / (pmax - pmin + 1) * ROLL_H)
                for ex, al in [(5, 38), (3, 70), (1, 130), (0, 215)]:
                    d.rounded_rectangle([x0 - ex, y0 - ex, x1 + ex, y0 + nh - 1 + ex],
                                        radius=2 + ex, fill=(*GLOW, al))
            R.blend(frame, np.array(ov), STRIP_Y, 0)
        R.blend(frame, ph, STRIP_Y, PLAYHEAD_X - ph.shape[1] // 2)
        for s0, s1, lbl, conf in chord_segs:
            if t < s0 - 0.3 or t > s1 + 0.3:
                continue
            fc = R.fade_env(t, s0 + 0.13, s1 + 0.12, 0.12, 0.12)
            if fc > 0:
                ci = chord_imgs[lbl]
                R.blend(frame, ci, PANEL_Y0 - 32, PLAYHEAD_X - ci.shape[1] // 2,
                        fc * min(1.0, 0.45 + conf * 0.8))

        # ---- scrolling sheet music (ducks under the centered text) ----
        ft = R.fade_env(t, T["visible"][0], T["visible"][1], 1.4, 1.6)
        fe = R.fade_env(t, end_start, DUR, 2.2, 0.001)
        fqs = [R.fade_env(t, qtime - qhold, qtime + qhold, 1.6, 1.6) for qtime in qt]
        score.draw(frame, t, int(t * FPS), duck_env=max(ft, fe, *fqs))

        if ft > 0:
            R.blend(frame, title_img, 150, (W - title_img.shape[1]) // 2, ft)
        for qi, fq in enumerate(fqs):
            if fq > 0:
                R.blend(frame, quote_imgs[qi], 170, (W - quote_imgs[qi].shape[1]) // 2, fq * 0.96)
        if fe > 0:
            frame[:] = (frame * (1.0 - 0.55 * fe)).astype(np.uint8)
            R.blend(frame, fin_img, 380, (W - fin_img.shape[1]) // 2, fe)
        fade = 1.0
        if t < R.CFG["video_fade_in"]:
            fade = t / R.CFG["video_fade_in"]
        elif t > DUR - R.CFG["video_fade_out"]:
            fade = max(0.0, (DUR - t) / R.CFG["video_fade_out"])
        if fade < 1.0:
            frame[:] = (frame * fade).astype(np.uint8)
        return frame

    if mode == "stills":
        for t in R.CFG["still_times"]:
            p = subprocess.run(
                ["ffmpeg", "-v", "error", "-ss", str(R.START + t), "-i", R.SRC,
                 "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                capture_output=True)
            fr = np.frombuffer(p.stdout[:W * H * 3], np.uint8).reshape(H, W, 3)
            out_p = os.path.join(R.WORK, f"still_s_{t:06.1f}.png")
            Image.fromarray(render_frame(fr, t)).save(out_p)
            print("wrote", out_p)
        return

    workers = ARGS.workers or R.CFG.get("render_workers", 10)
    if ARGS.chunk is None and workers > 1:
        per = -(-NF // workers)
        procs, parts = [], []
        for i in range(workers):
            f0, f1 = i * per, min((i + 1) * per, NF)
            if f0 >= f1:
                break
            part = os.path.join(R.WORK, f"chunk_s_{i:02d}.mp4")
            parts.append(part)
            procs.append(subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "full",
                 "--workers", "1", "--chunk", f"{f0}:{f1}", "--chunk-out", part],
                stdout=subprocess.DEVNULL if i else None))
        t0 = time.time()
        for p in procs:
            if p.wait() != 0:
                raise RuntimeError("chunk renderer failed")
        lst = os.path.join(R.WORK, "chunks_s.txt")
        open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                        "-i", lst, "-i", R.TAKE_AUDIO, "-map", "0:v", "-map", "1:a",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest",
                        "-movflags", "+faststart", OUT], check=True)
        for p in parts:
            os.remove(p)
        os.remove(lst)
        print(f"done: {NF} frames in {(time.time()-t0)/60:.1f} min "
              f"({workers} workers) -> {OUT}")
        return

    f0, f1 = map(int, ARGS.chunk.split(":")) if ARGS.chunk else (0, NF)
    n_target = f1 - f0
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-ss", str(R.START + f0 / FPS), "-i", R.SRC,
         "-t", str(n_target / FPS + 0.5),
         "-vf", f"fps={FPS}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=W * H * 3 * 4)
    if ARGS.chunk:
        enc_out = ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                   "-pix_fmt", "yuv420p", "-threads", "2", ARGS.chunk_out]
        enc_in = []
    else:
        enc_in = ["-i", R.TAKE_AUDIO, "-map", "0:v", "-map", "1:a"]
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
