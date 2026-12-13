"""Событийный симулятор FogVideo, откалиброванный по замерам profile_<scene>.json.

Модель: N потоков (2 кадр/с), F туманных узлов (1 ядро, замедление SLOW), облачный узел
(C ядер), общий канал площадки fog->cloud (B, RTT). Стратегии размещения распознавания:
cloud, fog, rr, greedy (НИР2), forecast (greedy + прогноз очереди облака).
"""
import heapq, json, os, itertools
import numpy as np

D = os.path.join(os.path.dirname(__file__), "..", "data")
_PROF = {}


def profile(scene):
    if scene not in _PROF:
        _PROF[scene] = json.load(open(os.path.join(D, f"profile_{scene}.json")))
    return _PROF[scene]


LINKS = {"L1": (10e6, 0.040), "L2": (5e6, 0.080), "L3": (50e6, 0.020)}


class Node:
    def __init__(self, nid, kind, cores=1, slow=1.0, cap=16):
        self.id, self.kind, self.cores, self.slow, self.cap = nid, kind, cores, slow, cap
        self.q, self.busy, self.alive = [], 0, True
        self.busy_time = 0.0
        self.tbar = None
        self.pub = (0, None, 0.0, 0.0)  # (q, tbar, util, time)
        self.win_busy = 0.0
        self.sent_since = 0


class Sim:
    def __init__(self, n_streams=8, n_fog=1, strategy="greedy", scene="S1", link="L1", seed=0,
                 dur=60.0, warm=5.0, slow=3.0, cloud_cores=1, md_half=False, tmax=0.5, umax=0.85,
                 pub=1.0, hb_timeout=3.0, fail=None, fault_handling=True):
        self.rng = np.random.default_rng(seed)
        self.N, self.F, self.strat, self.scene = n_streams, n_fog, strategy, scene
        self.B, self.rtt = LINKS[link]
        self.dur, self.warm, self.tmax, self.umax, self.pubT = dur, warm, tmax, umax, pub
        self.md_key = "t_md_half" if md_half else "t_md"
        self.prof = profile(scene)
        self.fog = [Node(i, "fog", slow=slow) for i in range(n_fog)]
        self.cloud = Node("c", "cloud", cores=cloud_cores, cap=16 * cloud_cores)
        self.assign = {s: s % n_fog for s in range(n_streams)}
        self.offset = {s: int(self.rng.integers(len(self.prof))) for s in range(n_streams)}
        self.phase = {s: (s / n_streams) * 0.5 + self.rng.uniform(0, 0.01) for s in range(n_streams)}
        self.ev, self.cnt = [], itertools.count()
        self.link_free, self.link_q, self.link_backlog = 0.0, 0, 0
        self.link_bytes = 0
        self.rr = 0
        self.site_sent = 0
        self.fail, self.fh, self.hb_timeout = fail, fault_handling, hb_timeout
        self.dead_known = set()
        self.rec = []  # (arrival, stream, outcome, latency, place)

    # ---------- события ----------
    def at(self, t, fn, *a):
        heapq.heappush(self.ev, (t, next(self.cnt), fn, a))

    def run(self):
        for s in range(self.N):
            self.at(self.phase[s], self.frame, s, 0)
        t = 0.0
        while t <= self.dur:
            self.at(t, self.publish); t += self.pubT
        if self.fail:
            kind, t0, t1 = self.fail
            self.at(t0, self.set_alive, kind, False)
            if t1:
                self.at(t1, self.set_alive, kind, True)
        while self.ev:
            t, _, fn, a = heapq.heappop(self.ev)
            if t > self.dur + 5:
                break
            self.now = t
            fn(*a)
        return self.metrics()

    def node(self, kind):
        return self.cloud if kind == "cloud" else self.fog[int(kind[3:])]

    def set_alive(self, kind, v):
        n = self.node(kind)
        n.alive = v
        if not v:
            for task in n.q:
                self.result(task, "lost", None)
            n.q = []
        if self.fh:
            # обнаружение по пропуску heartbeat; восстановление - по первой публикации
            if not v:
                self.at(self.now + self.hb_timeout, self.detect, kind)

    def detect(self, kind):
        n = self.node(kind)
        if n.alive:
            return
        self.dead_known.add(kind)
        if n.kind == "fog":  # перераспределение потоков отказавшего узла
            alive = [f for f in self.fog if f.alive]
            for s, f in self.assign.items():
                if f == n.id and alive:
                    tgt = min(alive, key=lambda x: sum(1 for v in self.assign.values() if v == x.id))
                    self.assign[s] = tgt.id

    def publish(self):
        for n in self.fog + [self.cloud]:
            if not n.alive:
                continue  # отказавший узел не публикует состояние
            util = n.win_busy / (self.pubT * n.cores)
            n.pub = (len(n.q), n.tbar, min(util, 1.0), self.now)
            n.win_busy = 0.0
            n.sent_since = 0
            name = "cloud" if n.kind == "cloud" else f"fog{n.id}"
            if n.kind == "cloud":
                self.site_sent = 0
            self.dead_known.discard(name)

    # ---------- поступление кадра ----------
    def frame(self, s, i):
        t_next = self.phase[s] + (i + 1) * 0.5
        if t_next <= self.dur:
            self.at(t_next, self.frame, s, i + 1)
        p = self.prof[(self.offset[s] + i) % len(self.prof)]
        task = {"s": s, "arr": self.now, "p": p}
        if self.strat == "cloud":
            task.update(kind="full", bytes=p["full_bytes"])
            self.send(task)
            return
        f = self.fog[self.assign[s]]
        task["kind"] = "md"
        self.enqueue(f, task)

    # ---------- узлы ----------
    def enqueue(self, n, task):
        if not n.alive or len(n.q) >= n.cap:
            self.result(task, "lost", None); return
        n.q.append(task)
        self.try_start(n)

    def service(self, n, task):
        p = task["p"]
        if task["kind"] == "md":
            t = p[self.md_key]
        elif task["kind"] == "rec":
            t = p["t_nano_roi"]
        else:  # full: детекция + распознавание в облаке
            t = p["t_md"] + (p["t_nano_roi"] if p["motion"] else 0)
        return t / 1000.0 * n.slow

    def try_start(self, n):
        while n.busy < n.cores and n.q and n.alive:
            task = n.q.pop(0)
            n.busy += 1
            st = self.service(n, task)
            n.busy_time += st; n.win_busy += st
            if task["kind"] == "rec":
                n.tbar = st if n.tbar is None else 0.9 * n.tbar + 0.1 * st
            self.at(self.now + st, self.done, n, task)

    def done(self, n, task):
        n.busy -= 1
        if not n.alive:
            self.result(task, "lost", None); return
        k = task["kind"]
        if k == "md":
            if not task["p"]["motion"]:
                self.result(task, "nomotion", "fog")
            else:
                self.place(n, task)
        elif k == "rec":
            if n.kind == "cloud":
                self.at(self.now + self.rtt / 2, self.result, task, "rec", "cloud")
            else:
                self.result(task, "rec", "fog")
        else:
            out = "rec" if task["p"]["motion"] else "nomotion"
            self.at(self.now + self.rtt / 2, self.result, task, out, "cloud")
        self.try_start(n)

    # ---------- канал ----------
    def send(self, task):
        if self.link_q >= 16:
            self.result(task, "lost", None); return
        self.link_q += 1; self.link_backlog += task["bytes"]
        start = max(self.now, self.link_free)
        self.link_free = start + task["bytes"] * 8 / self.B
        self.at(self.link_free, self.link_out, task)

    def link_out(self, task):
        self.link_q -= 1; self.link_backlog -= task["bytes"]
        if task["arr"] >= self.warm:
            self.link_bytes += task["bytes"]
        self.at(self.now + self.rtt / 2, self.enqueue, self.cloud, task)

    # ---------- планировщик ----------
    def place(self, f, task):
        p = task["p"]
        task["bytes"] = p["roi_bytes"]
        if self.strat == "fog":
            return self.local(f, task)
        if self.strat == "rr":
            self.rr ^= 1
            return self.local(f, task) if self.rr else self.remote(f, task)
        w = self.now - task["arr"]
        cand = []
        # туманный узел: собственное состояние известно точно
        tf = f.tbar if f.tbar else p["t_nano_roi"] / 1000 * f.slow
        Tf = len(f.q) * tf + tf
        if w + Tf <= self.tmax and f.pub[2] <= self.umax:
            cand.append((Tf, "fog"))
        c = self.cloud
        if not ("cloud" in self.dead_known) and self.link_q < 16:
            qc, tc, uc, tpub = c.pub
            tc = tc or p["t_nano_roi"] / 1000
            if self.strat == "forecast":
                age = self.now - tpub
                # прогноз: опубликованная очередь + все задачи, отправленные площадкой после
                # публикации (счётчик шлюза), минус задачи, обслуженные за прошедшее время
                qc = max(0.0, qc + self.site_sent - age * c.cores / tc)
                uc = min(1.0, uc + self.site_sent * tc / (self.pubT * c.cores))
            Tc = (qc / c.cores) * tc + tc + (self.link_backlog + task["bytes"]) * 8 / self.B + self.rtt
            if w + Tc <= self.tmax and uc <= self.umax:
                cand.append((Tc, "cloud"))
        if not cand:
            return self.result(task, "degraded", "fog")
        return self.local(f, task) if min(cand)[1] == "fog" else self.remote(f, task)

    def local(self, f, task):
        task["kind"] = "rec"; self.enqueue(f, task)

    def remote(self, f, task):
        task["kind"] = "rec"; f.sent_since += 1; self.site_sent += 1; self.send(task)

    # ---------- результаты ----------
    def result(self, task, outcome, place):
        if task.get("_done"):
            return
        task["_done"] = True
        if task["arr"] < self.warm:
            return
        lat = self.now - task["arr"] if outcome != "lost" else None
        self.rec.append((task["arr"], task["s"], outcome, lat, place, task["p"]["motion"]))

    def metrics(self):
        r = self.rec
        T = self.dur - self.warm
        mot = [x for x in r if x[5]]
        rec = [x for x in mot if x[2] == "rec"]
        lat = np.array([x[3] for x in rec]) * 1000 if rec else np.array([np.nan])
        ok = sum(1 for x in rec if x[3] <= self.tmax)
        return {
            "lat_med": float(np.median(lat)), "lat_p95": float(np.percentile(lat, 95)),
            "traffic_mbps": self.link_bytes * 8 / T / 1e6,
            "lost": sum(1 for x in r if x[2] == "lost") / max(1, len(r)),
            "degraded": sum(1 for x in mot if x[2] == "degraded") / max(1, len(mot)),
            "useful": ok / max(1, len(mot)),
            "fog_util": min(1.0, float(np.mean([f.busy_time for f in self.fog]) / self.dur)),
            "cloud_util": min(1.0, self.cloud.busy_time / (self.dur * self.cloud.cores)),
            "cloud_share": sum(1 for x in rec if x[4] == "cloud") / max(1, len(rec)),
            "n_motion": len(mot),
        }

    def timeline(self, bin_s=1.0):
        """Доля полезно обработанных кадров с движением по секундам."""
        bins = {}
        for a, s, o, l, pl, m in self.rec:
            if not m:
                continue
            b = int(a // bin_s)
            tot, ok = bins.get(b, (0, 0))
            bins[b] = (tot + 1, ok + (1 if o == "rec" and l <= self.tmax else 0))
        return sorted((b * bin_s, ok / tot) for b, (tot, ok) in bins.items())


def run(**kw):
    return Sim(**kw).run()


if __name__ == "__main__":
    for st in ["cloud", "fog", "rr", "greedy", "forecast"]:
        m = run(n_streams=8, strategy=st)
        print(st, {k: round(v, 3) for k, v in m.items()})
