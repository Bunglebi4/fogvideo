"""Реальный прогон прототипа: туманный узел, облачный узел и сборщик событий
как отдельные процессы; обмен через ZeroMQ, события сохраняются в SQLite.

python3 rt.py <strategy: prop|nir2> <n_streams> <duration_s>
"""
import sys, os, time, json, sqlite3, threading, queue
import multiprocessing as mp
import numpy as np, cv2, zmq

D = os.path.join(os.path.dirname(__file__), "..", "data")
TASK, STATE, EVENT = "tcp://127.0.0.1:5601", "tcp://127.0.0.1:5602", "tcp://127.0.0.1:5603"
RESULT = "tcp://127.0.0.1:5604"
B, RTT, SLOW, TMAX, CAP, PUB = 10e6, 0.040, 3.0, 0.5, 16, 1.0


def pin(core):
    try:
        os.sched_setaffinity(0, {core})
    except Exception:
        pass


# ---------------- облачный узел ----------------
def cloud(stop):
    pin(1)
    from proc import YoloxDetector
    det = YoloxDetector(os.path.join(D, "yolox_nano.onnx"), 416)
    ctx = zmq.Context()
    rx = ctx.socket(zmq.PULL); rx.bind(TASK)
    st = ctx.socket(zmq.PUB); st.bind(STATE)
    tx = ctx.socket(zmq.PUSH); tx.connect(RESULT)
    q, busy, tbar, last = [], 0.0, None, time.time()
    pend = []  # результаты, задержанные на RTT/2 (обратный путь)
    while not stop.is_set():
        while pend and pend[0][0] <= time.time():
            tx.send_json(pend.pop(0)[1])
        while rx.poll(0):
            m = rx.recv_multipart()
            if len(q) < CAP:
                q.append(m)
        now = time.time()
        if now - last >= PUB:
            st.send_json({"q": len(q), "tbar": tbar, "util": min(1, busy / (now - last)), "t": now})
            busy, last = 0.0, now
        if not q:
            rx.poll(2); continue
        hdr, jpg = q.pop(0)
        h = json.loads(hdr)
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        t0 = time.perf_counter(); dets = det(img); dt = time.perf_counter() - t0
        busy += dt; tbar = dt if tbar is None else 0.9 * tbar + 0.1 * dt
        h.update(n_obj=len(dets), place="cloud")
        pend.append((time.time() + RTT / 2, h))


# ---------------- сборщик событий ----------------
def collector(stop, dbpath):
    pin(1)
    ctx = zmq.Context()
    rx = ctx.socket(zmq.PULL); rx.bind(EVENT)
    db = sqlite3.connect(dbpath)
    db.execute("CREATE TABLE IF NOT EXISTS events(stream INT, frame INT, t_arr REAL, t_done REAL,"
               " outcome TEXT, place TEXT, n_obj INT, x0 INT, y0 INT, x1 INT, y1 INT)")
    buf, last, ins_t, n = [], time.time(), [], 0
    while not stop.is_set() or rx.poll(0):
        if rx.poll(100):
            e = rx.recv_json()
            r = e.get("roi") or [None] * 4
            buf.append((e["s"], e["i"], e["arr"], e["done"], e["out"], e.get("place"), e.get("n_obj"), *r))
        if buf and (len(buf) >= 50 or time.time() - last > 0.5):
            t0 = time.perf_counter()
            db.executemany("INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?,?)", buf); db.commit()
            ins_t.append((time.perf_counter() - t0) / len(buf)); n += len(buf)
            buf, last = [], time.time()
    db.close()
    json.dump({"n": n, "ins_ms_per_event": 1000 * float(np.mean(ins_t)) if ins_t else None},
              open(dbpath + ".stats.json", "w"))


# ---------------- туманный узел ----------------
def fog(stop, strategy, n_streams, dur, scene_frames, out):
    pin(0)
    from proc import MotionDetector, YoloxDetector, jpeg_size
    det = YoloxDetector(os.path.join(D, "yolox_nano.onnx"), 416)
    half = strategy == "prop"
    md = [MotionDetector(0.5 if half else 1.0) for _ in range(n_streams)]
    ctx = zmq.Context()
    tx = ctx.socket(zmq.PUSH); tx.connect(TASK)
    ev = ctx.socket(zmq.PUSH); ev.connect(EVENT)
    res = ctx.socket(zmq.PULL); res.bind(RESULT)
    sub = ctx.socket(zmq.SUB); sub.connect(STATE); sub.setsockopt_string(zmq.SUBSCRIBE, "")
    cstate = {"q": 0, "tbar": None, "util": 0, "t": time.time()}
    link_q = queue.Queue(); backlog = [0]; site_sent = [0]

    def link():  # эмуляция канала 10 Мбит/с, RTT 40 мс
        while not stop.is_set():
            try:
                hdr, jpg = link_q.get(timeout=0.1)
            except queue.Empty:
                continue
            time.sleep(len(jpg) * 8 / B)
            backlog[0] -= len(jpg)
            threading.Timer(RTT / 2, lambda h=hdr, j=jpg: tx.send_multipart([h, j])).start()
    threading.Thread(target=link, daemon=True).start()

    N = len(scene_frames)
    rng = np.random.default_rng(0)
    off = [int(rng.integers(N)) for _ in range(n_streams)]
    t0 = time.time() + 1.0
    sched = [(t0 + s / n_streams * 0.5, s, 0) for s in range(n_streams)]
    q, tbar_f, busy, last_pub, util_f = [], None, 0.0, time.time(), 0.0
    stats = {"sent_bytes": 0, "warm": 5.0}

    def emit(task, out_, place, roi=None, n_obj=None):
        ev.send_json({"s": task["s"], "i": task["i"], "arr": task["arr"], "done": time.time(),
                      "out": out_, "place": place, "roi": roi, "n_obj": n_obj})

    def work(dt):  # эмуляция более слабого узла: занятость растягивается в SLOW раз
        time.sleep(dt * (SLOW - 1))

    while time.time() < t0 + dur:
        now = time.time()
        # поступление кадров
        while sched and sched[0][0] <= now:
            sched.sort(); ta, s, i = sched.pop(0)
            sched.append((ta + 0.5, s, i + 1)); sched.sort()
            task = {"s": s, "i": i, "arr": ta, "kind": "md"}
            if len(q) >= CAP:
                emit(task, "lost", None)
            else:
                q.append(task)
        # результаты облака
        while res.poll(0):
            h = res.recv_json(); task = h
            emit(task, "rec", "cloud", h.get("roi"), h.get("n_obj"))
        while sub.poll(0):
            cstate = sub.recv_json(); site_sent[0] = 0
        if now - last_pub >= PUB:
            util_f = busy / (now - last_pub); busy, last_pub = 0.0, now
        if not q:
            time.sleep(0.002); continue
        task = q.pop(0)
        f = scene_frames[(off[task["s"]] + task["i"] * 5) % N]
        if task["kind"] == "md":
            tt = time.perf_counter(); roi, _ = md[task["s"]](f); dt = time.perf_counter() - tt
            work(dt); busy += dt * SLOW
            if roi is None:
                emit(task, "nomotion", "fog"); continue
            x0, y0, x1, y1 = roi
            ok, jpg = cv2.imencode(".jpg", f[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 80])
            jpg = jpg.tobytes()
            task.update(roi=[x0, y0, x1, y1])
            # планировщик
            w = time.time() - task["arr"]
            tf = tbar_f or 0.017 * SLOW
            cand = []
            Tf = len(q) * tf + tf
            if w + Tf <= TMAX and (half or util_f <= 0.85):
                cand.append((Tf, "fog"))
            tc = cstate["tbar"] or 0.017
            qc = cstate["q"]
            if half:
                age = time.time() - cstate["t"]
                qc = max(0.0, qc + site_sent[0] - age / tc)
            Tc = qc * tc + tc + (backlog[0] + len(jpg)) * 8 / B + RTT
            if w + Tc <= TMAX and (half or cstate["util"] <= 0.85) and link_q.qsize() < 16:
                cand.append((Tc, "cloud"))
            if not cand:
                emit(task, "degraded", "fog", task["roi"]); continue
            if min(cand)[1] == "fog":
                task["kind"] = "rec"; q.insert(0, task)
            else:
                backlog[0] += len(jpg); site_sent[0] += 1
                if task["arr"] - t0 >= stats["warm"]:
                    stats["sent_bytes"] += len(jpg)
                link_q.put((json.dumps({k: task[k] for k in ("s", "i", "arr", "roi")}).encode(), jpg))
        else:
            x0, y0, x1, y1 = task["roi"]
            tt = time.perf_counter(); dets = det(f[y0:y1, x0:x1]); dt = time.perf_counter() - tt
            work(dt); busy += dt * SLOW
            tbar_f = dt * SLOW if tbar_f is None else 0.9 * tbar_f + 0.1 * dt * SLOW
            emit(task, "rec", "fog", task["roi"], len(dets))
    time.sleep(1.0)
    while res.poll(200):
        h = res.recv_json(); emit(h, "rec", "cloud", h.get("roi"), h.get("n_obj"))
    stats["t0"] = t0; stats["dur"] = dur
    json.dump(stats, open(out, "w"))


def main():
    strategy, n, dur = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    cap = cv2.VideoCapture(os.path.join(D, "vtest.avi")); frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    db = os.path.join(D, f"events_{strategy}_{n}.db")
    if os.path.exists(db): os.remove(db)
    stop = mp.Event()
    pc = mp.Process(target=cloud, args=(stop,)); pc.start()
    pe = mp.Process(target=collector, args=(stop, db)); pe.start()
    time.sleep(1.5)
    out = os.path.join(D, f"rt_{strategy}_{n}.json")
    pf = mp.Process(target=fog, args=(stop, strategy, n, dur, frames, out)); pf.start()
    pf.join(); time.sleep(1.0); stop.set(); pc.join(); pe.join()
    st = json.load(open(out)); con = sqlite3.connect(db)
    rows = con.execute("SELECT t_arr, t_done, outcome, place, x0 FROM events").fetchall()
    rows = [r for r in rows if r[0] - st["t0"] >= st["warm"]]
    mot = [r for r in rows if r[2] in ("rec", "degraded") or (r[2] == "lost")]
    rec = [r for r in rows if r[2] == "rec"]
    lat = np.array([r[1] - r[0] for r in rec] or [np.nan]) * 1000
    T = st["dur"] - st["warm"]
    m = {"n_events": len(rows), "lat_med": float(np.median(lat)), "lat_p95": float(np.percentile(lat, 95)),
         "useful": sum(1 for r in rec if (r[1] - r[0]) <= TMAX) / max(1, len(mot)),
         "lost": sum(1 for r in rows if r[2] == "lost") / max(1, len(rows)),
         "degraded": sum(1 for r in rows if r[2] == "degraded") / max(1, len(mot)),
         "cloud_share": sum(1 for r in rec if r[3] == "cloud") / max(1, len(rec)),
         "traffic_mbps": st["sent_bytes"] * 8 / T / 1e6,
         "db": json.load(open(db + ".stats.json")), "db_bytes": os.path.getsize(db)}
    print(json.dumps(m))
    json.dump(m, open(os.path.join(D, f"rt_{strategy}_{n}_metrics.json"), "w"))


if __name__ == "__main__":
    main()
