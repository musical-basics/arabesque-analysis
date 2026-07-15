"""Chord ground-truth annotator — local server with SQLite persistence.

Run from pipeline/:  ./venv/bin/python research/annotator_server.py
Then open http://localhost:8765

Storage (research/annotations.db):
- doc            current span partition (JSON) + action counter
- undo_stack     rolling last-10 states (undo); redo_stack mirrors it
- backups        3 tiers: level 1 every 10 actions (kept 7 days),
                 level 2 every 100 actions (kept 7 weeks),
                 level 3 every 1000 actions (never auto-deleted)

The timeline is a contiguous partition of [0, DUR] into chord spans
separated by dividers, initially seeded from the engine's own segments
(gaps become "none"). Every mutation from the GUI is one action.
"""
import os, sys, json, re, sqlite3, subprocess
from datetime import datetime, timedelta
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import render as R

DB_PATH = os.path.join(HERE, "annotations.db")
TEMPLATE = os.path.join(HERE, "annotator_template.html")
PORT = 8765

# ---------------------------------------------------------------- meta
print("loading notes + engine segments...")
NOTES = R.load_notes()
SEGS = R.chord_segments_cached(R.pedal_extend(NOTES, R.load_pedal()))
META = {
    "notes": [[round(a, 3), round(b, 3), p, v] for a, b, p, v in NOTES],
    "segs": [[round(a, 2), round(b, 2), l, round(c, 2)] for a, b, l, c in SEGS],
    "dur": round(R.DUR, 2),
}
MP3 = os.path.join(R.WORK, "take_audio.mp3")
if not os.path.exists(MP3):
    R.ensure_audio()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", R.TAKE_AUDIO,
                    "-ac", "1", "-b:a", "96k", MP3], check=True)

# ---------------------------------------------------------------- db
def db():
    c = sqlite3.connect(DB_PATH)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def now():
    return datetime.now().isoformat(timespec="seconds")


def initial_spans():
    spans = []
    cur = 0.0
    for t0, t1, lbl, conf in SEGS:
        if t0 - cur > 0.05:
            spans.append({"t0": round(cur, 2), "t1": round(t0, 2), "label": "none"})
        spans.append({"t0": round(t0, 2), "t1": round(t1, 2), "label": lbl})
        cur = t1
    if R.DUR - cur > 0.05:
        spans.append({"t0": round(cur, 2), "t1": round(R.DUR, 2), "label": "none"})
    else:
        spans[-1]["t1"] = round(R.DUR, 2)
    for i in range(1, len(spans)):  # enforce contiguity
        spans[i]["t0"] = spans[i - 1]["t1"]
    return spans


def init_db():
    c = db()
    c.executescript("""
      CREATE TABLE IF NOT EXISTS doc(
        id INTEGER PRIMARY KEY CHECK(id=1), json TEXT NOT NULL,
        action_count INTEGER NOT NULL DEFAULT 0, updated_at TEXT);
      CREATE TABLE IF NOT EXISTS undo_stack(
        seq INTEGER PRIMARY KEY AUTOINCREMENT, json TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS redo_stack(
        seq INTEGER PRIMARY KEY AUTOINCREMENT, json TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS backups(
        id INTEGER PRIMARY KEY AUTOINCREMENT, level INTEGER NOT NULL,
        json TEXT NOT NULL, action_count INTEGER, created_at TEXT);
    """)
    if not c.execute("SELECT 1 FROM doc WHERE id=1").fetchone():
        c.execute("INSERT INTO doc(id, json, action_count, updated_at) VALUES(1,?,0,?)",
                  (json.dumps(initial_spans()), now()))
        print("seeded initial spans from engine segments")
    c.commit()
    c.close()


def state(c):
    j, n = c.execute("SELECT json, action_count FROM doc WHERE id=1").fetchone()
    undo_n = c.execute("SELECT COUNT(*) FROM undo_stack").fetchone()[0]
    redo_n = c.execute("SELECT COUNT(*) FROM redo_stack").fetchone()[0]
    return {"spans": json.loads(j), "action_count": n, "undo_n": undo_n, "redo_n": redo_n}


def validate(spans):
    if not isinstance(spans, list) or not spans:
        raise ValueError("spans must be a non-empty list")
    prev = 0.0
    for s in spans:
        t0, t1 = float(s["t0"]), float(s["t1"])
        if abs(t0 - prev) > 0.05 or t1 <= t0:
            raise ValueError(f"spans not contiguous at {t0}")
        s["t0"], s["t1"] = round(t0, 2), round(t1, 2)
        s["label"] = str(s.get("label", ""))[:60]
        prev = t1
    if abs(prev - R.DUR) > 0.5:
        raise ValueError("spans must cover the full duration")
    spans[0]["t0"] = 0.0
    spans[-1]["t1"] = round(R.DUR, 2)
    return spans


def commit(spans):
    spans = validate(spans)
    c = db()
    cur_json, n = c.execute("SELECT json, action_count FROM doc WHERE id=1").fetchone()
    c.execute("INSERT INTO undo_stack(json) VALUES(?)", (cur_json,))
    c.execute("DELETE FROM undo_stack WHERE seq NOT IN "
              "(SELECT seq FROM undo_stack ORDER BY seq DESC LIMIT 10)")
    c.execute("DELETE FROM redo_stack")
    n += 1
    j = json.dumps(spans)
    c.execute("UPDATE doc SET json=?, action_count=?, updated_at=? WHERE id=1", (j, n, now()))
    level = 3 if n % 1000 == 0 else 2 if n % 100 == 0 else 1 if n % 10 == 0 else 0
    if level:
        c.execute("INSERT INTO backups(level, json, action_count, created_at) VALUES(?,?,?,?)",
                  (level, j, n, now()))
        c.execute("DELETE FROM backups WHERE level=1 AND created_at < ?",
                  ((datetime.now() - timedelta(days=7)).isoformat(),))
        c.execute("DELETE FROM backups WHERE level=2 AND created_at < ?",
                  ((datetime.now() - timedelta(weeks=7)).isoformat(),))
    c.commit()
    out = state(c)
    c.close()
    return out


def undo_redo(kind):
    src, dst = ("undo_stack", "redo_stack") if kind == "undo" else ("redo_stack", "undo_stack")
    c = db()
    row = c.execute(f"SELECT seq, json FROM {src} ORDER BY seq DESC LIMIT 1").fetchone()
    if row:
        cur_json = c.execute("SELECT json FROM doc WHERE id=1").fetchone()[0]
        c.execute(f"INSERT INTO {dst}(json) VALUES(?)", (cur_json,))
        c.execute(f"DELETE FROM {dst} WHERE seq NOT IN "
                  f"(SELECT seq FROM {dst} ORDER BY seq DESC LIMIT 10)")
        c.execute("UPDATE doc SET json=?, updated_at=? WHERE id=1", (row[1], now()))
        c.execute(f"DELETE FROM {src} WHERE seq=?", (row[0],))
        c.commit()
    out = state(c)
    c.close()
    return out


def list_backups():
    c = db()
    rows = c.execute("SELECT id, level, action_count, created_at FROM backups "
                     "ORDER BY id DESC LIMIT 60").fetchall()
    c.close()
    return [{"id": r[0], "level": r[1], "action_count": r[2], "created_at": r[3]} for r in rows]


def restore_backup(bid):
    c = db()
    row = c.execute("SELECT json FROM backups WHERE id=?", (bid,)).fetchone()
    c.close()
    if not row:
        raise ValueError("no such backup")
    return commit(json.loads(row[0]))  # restoring is itself an undoable action


# ---------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path, ctype):
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        with open(path, "rb") as f:
            if rng:
                m = re.match(r"bytes=(\d*)-(\d*)", rng)
                start = int(m.group(1) or 0)
                end = min(int(m.group(2) or size - 1), size - 1)
                f.seek(start)
                data = f.read(end - start + 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                data = f.read()
                self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def do_GET(self):
        try:
            if self.path == "/" or self.path.startswith("/index"):
                html = open(TEMPLATE).read().encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif self.path == "/audio.mp3":
                self.send_file(MP3, "audio/mpeg")
            elif self.path == "/api/meta":
                self.send_json(META)
            elif self.path == "/api/state":
                c = db(); out = state(c); c.close()
                self.send_json(out)
            elif self.path == "/api/backups":
                self.send_json(list_backups())
            else:
                self.send_json({"error": "not found"}, 404)
        except BrokenPipeError:
            pass
        except Exception as e:
            self.send_json({"error": str(e)}, 500)

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or b"{}"))
            if self.path == "/api/commit":
                self.send_json(commit(body["spans"]))
            elif self.path == "/api/undo":
                self.send_json(undo_redo("undo"))
            elif self.path == "/api/redo":
                self.send_json(undo_redo("redo"))
            elif self.path == "/api/restore":
                self.send_json(restore_backup(int(body["id"])))
            else:
                self.send_json({"error": "not found"}, 404)
        except Exception as e:
            self.send_json({"error": str(e)}, 400)


if __name__ == "__main__":
    init_db()
    port = PORT
    while True:
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            port += 1
    print(f"annotator running at http://localhost:{port}")
    srv.serve_forever()
