import json, itertools, numpy as np
from multiprocessing import Pool
from sim import Sim

SEEDS = range(5)
STRAT = {  # имя -> параметры
    "cloud": dict(strategy="cloud"),
    "fog": dict(strategy="fog"),
    "rr": dict(strategy="rr", md_half=True),
    "nir2": dict(strategy="greedy", umax=0.85),
    "prop": dict(strategy="forecast", md_half=True, umax=1.01),
}

def one(args):
    key, kw = args
    s = Sim(**kw); m = s.run()
    if kw.get("fail"):
        m["timeline"] = s.timeline()
    return key, m

def agg(ms):
    out = {}
    for k in ms[0]:
        if k == "timeline": out[k] = ms[0][k]; continue
        v = np.array([m[k] for m in ms], float)
        out[k] = [float(np.nanmedian(v)), float(np.nanmin(v)), float(np.nanmax(v))]
    return out

jobs = []
# E2: сцены x профили канала, 8 потоков, 1 туманный узел
for sc, ln, st in itertools.product(["S1", "S2", "S3"], ["L1", "L2", "L3"], ["cloud", "fog", "nir2", "prop"]):
    for sd in SEEDS:
        jobs.append((("E2", sc, ln, st), dict(n_streams=8, n_fog=1, scene=sc, link=ln, seed=sd, **STRAT[st])))
# E3: стратегии vs число потоков, 4 туманных узла
for N, st in itertools.product([8, 16, 24, 32, 40, 48, 56, 64], STRAT):
    for sd in SEEDS:
        jobs.append((("E3", N, st), dict(n_streams=N, n_fog=4, seed=sd, **STRAT[st])))
# E4: масштабирование по числу туманных узлов
for F, N in itertools.product([1, 2, 4, 8], [4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128]):
    for st in ["nir2", "prop"]:
        for sd in SEEDS[:3]:
            jobs.append((("E4", F, N, st), dict(n_streams=N, n_fog=F, seed=sd, **STRAT[st])))
# E5: отказы
for fh in [False, True]:
    for sd in SEEDS:
        jobs.append((("E5c", fh), dict(n_streams=48, n_fog=4, seed=sd, fail=("cloud", 20, 35), fault_handling=fh, **STRAT["prop"])))
        jobs.append((("E5f", fh), dict(n_streams=32, n_fog=4, seed=sd, fail=("fog1", 20, None), fault_handling=fh, **STRAT["prop"])))
for sd in SEEDS:
    jobs.append((("E5n",), dict(n_streams=48, n_fog=4, seed=sd, **STRAT["prop"])))

if __name__ == "__main__":
    with Pool(2) as p:
        res = p.map(one, jobs, chunksize=4)
    groups = {}
    for k, m in res: groups.setdefault(k, []).append(m)
    out = {"|".join(map(str, k)): agg(v) for k, v in groups.items()}
    json.dump(out, open("../data/results.json", "w"), indent=1)
    print(len(jobs), "runs")
