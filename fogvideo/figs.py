import json, os, numpy as np, cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.grid": True, "grid.alpha": .3})
R = json.load(open("../data/results.json")); O = "../fig"
C = {"cloud": "#4C72B0", "fog": "#DD8452", "rr": "#8C8C8C", "nir2": "#C44E52", "prop": "#55A868"}
L = {"cloud": "Облачная", "fog": "Туманная", "rr": "Циклическая", "nir2": "Планировщик НИР2", "prop": "Предложенный"}

# Рис. 1 архитектура
fig, ax = plt.subplots(figsize=(10, 5.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5.4)
def box(x, y, w, h, t, c="#EAF2FB"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9.5)
def arr(x0, y0, x1, y1, t="", d=0.12):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.2))
    if t: ax.text((x0 + x1) / 2, (y0 + y1) / 2 + d, t, ha="center", fontsize=8.5, color="#333")
for i, y in enumerate([4.2, 2.6, 1.0]):
    box(0.1, y, 1.4, 0.8, "Камеры\nгруппы %d" % (i + 1), "#F5F5F5")
    box(2.3, y - 0.1, 2.4, 1.0, "Туманный узел %d\nприём, детекция движения,\nROI, планировщик,\nлокальное распознавание" % (i + 1), "#FFF2E0")
    arr(1.5, y + 0.4, 2.3, y + 0.4, "кадры")
ax.text(3.5, 0.45, "…", ha="center", fontsize=14)
box(5.3, 2.3, 1.5, 1.4, "Шлюз\nплощадки\n(канал B, RTT,\nсчётчик задач)", "#F0F0F0")
for y in [4.6, 3.0, 1.4]:
    arr(4.75, y, 5.3, 3.0 + (y - 3.0) * 0.25)
box(7.4, 3.5, 2.4, 1.5, "Облачный узел\nраспознавание (YOLOX),\nпубликация состояния", "#E6F4EA")
box(7.4, 1.7, 2.4, 1.3, "Брокер ZeroMQ\nсобытия, состояние,\nheartbeat", "#EAF2FB")
box(7.4, 0.2, 2.4, 1.1, "Сборщик событий\nи БД SQLite;\nкоординатор", "#EAF2FB")
arr(6.8, 3.3, 7.4, 4.1); ax.text(6.95, 3.85, "ROI", fontsize=8.5)
arr(6.8, 2.7, 7.4, 2.35); ax.text(6.85, 2.25, "события", fontsize=8.5)
arr(8.6, 1.7, 8.6, 1.3)
arr(8.6, 3.5, 8.6, 3.0)
ax.annotate("", (4.7, 0.95), (7.4, 0.6), arrowprops=dict(arrowstyle="->", lw=1, ls="--", color="#555"))
ax.text(6.0, 0.45, "перераспределение потоков", fontsize=8.5, color="#555", ha="center")
plt.tight_layout(); plt.savefig(f"{O}/fig1_arch.png", dpi=200); plt.close()

# Рис. 2 сравнение детекторов на кадре
P = json.load(open("../data/profile_S1.json"))
cap = cv2.VideoCapture("../data/vtest.avi"); k = 300
cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, f = cap.read()
r = [x for x in P if x["k"] == k][0]
imgs = []
for key, col in [("det_hog_roi", (0, 0, 255)), ("det_nano_roi", (0, 200, 0))]:
    g = f.copy(); x0, y0, x1, y1 = r["roi"]; cv2.rectangle(g, (x0, y0), (x1, y1), (0, 220, 255), 2)
    for b in r[key]: cv2.rectangle(g, (b[0], b[1]), (b[2], b[3]), col, 2)
    imgs.append(g)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.7))
for a, g, t in zip(axs, imgs, ["а) HOG + SVM в ROI: %d" % len(r["det_hog_roi"]), "б) YOLOX-nano в ROI: %d" % len(r["det_nano_roi"])]):
    a.imshow(cv2.cvtColor(g, cv2.COLOR_BGR2RGB)); a.set_title(t, fontsize=11); a.axis("off")
plt.tight_layout(); plt.savefig(f"{O}/fig2_det.png", dpi=170); plt.close()
print("frame", k, len(r["det_ref"]), len(r["det_hog_roi"]), len(r["det_nano_roi"]))

# Рис. 3 стратегии
Ns = [8, 16, 24, 32, 40, 48, 56, 64]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for st in C:
    u = np.array([R[f"E3|{N}|{st}"]["useful"] for N in Ns]) * 100
    axs[0].plot(Ns, u[:, 0], "o-", color=C[st], label=L[st])
    axs[0].fill_between(Ns, u[:, 1], u[:, 2], color=C[st], alpha=.15)
    t = [R[f"E3|{N}|{st}"]["traffic_mbps"][0] for N in Ns]
    axs[1].plot(Ns, t, "o-", color=C[st], label=L[st])
axs[0].set_xlabel("Число видеопотоков"); axs[0].set_ylabel("Обработано в срок, %")
axs[1].set_xlabel("Число видеопотоков"); axs[1].set_ylabel("Трафик до облака, Мбит/с")
axs[1].axhline(10, ls="--", color="k", lw=.8); axs[0].legend(fontsize=9)
plt.tight_layout(); plt.savefig(f"{O}/fig3_strat.png", dpi=200); plt.close()

# Рис. 4 масштабирование
Fs = [1, 2, 4, 8]; NN = [4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128]
def capf(F, st):
    m = 0
    for N in NN:
        if R[f"E4|{F}|{N}|{st}"]["useful"][0] >= 0.945: m = N
        else: break
    return m
fig, ax = plt.subplots(figsize=(7, 4))
w = .35; x = np.arange(len(Fs))
for i, st in enumerate(["nir2", "prop"]):
    v = [capf(F, st) for F in Fs]; print(st, v)
    b = ax.bar(x + (i - .5) * w, v, w, color=C[st], label=L[st])
    ax.bar_label(b, fontsize=9)
ax.set_xticks(x, [str(F) for F in Fs]); ax.set_xlabel("Число туманных узлов")
ax.set_ylabel("Макс. число потоков\n(≥95% в срок)"); ax.legend()
plt.tight_layout(); plt.savefig(f"{O}/fig4_scale.png", dpi=200); plt.close()

# Рис. 5 отказы (один прогон, seed 0)
from sim import Sim
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for a, (fail, N, t) in zip(axs, [(("fog1", 20, None), 32, "а) отказ туманного узла 2 (t = 20 с)"),
                                 (("cloud", 20, 35), 48, "б) отказ облачного узла (20–35 с)")]):
    for fh, c, lb in [(False, "#C44E52", "без обработки отказов"), (True, "#55A868", "с обработкой отказов")]:
        s = Sim(n_streams=N, n_fog=4, strategy="forecast", md_half=True, umax=1.01, fail=fail, fault_handling=fh, dur=50)
        s.run(); tl = np.array(s.timeline(1.0))
        if fail[0] == "cloud":
            # доля событий движения, зафиксированных (распознано или упрощённый режим)
            bins = {}
            for arv, st_, o, l, pl, m in s.rec:
                if not m: continue
                b = int(arv); tot, ok = bins.get(b, (0, 0)); bins[b] = (tot + 1, ok + (o != "lost"))
            tl = np.array(sorted((b, ok / tot) for b, (tot, ok) in bins.items()))
        a.plot(tl[:, 0], tl[:, 1] * 100, color=c, label=lb, lw=1.6)
    a.axvspan(fail[1], fail[2] or 50, color="#999", alpha=.15)
    a.set_title(t, fontsize=11); a.set_xlabel("Время, с"); a.set_ylim(-3, 105)
axs[0].set_ylabel("Обработано в срок, %"); axs[1].set_ylabel("Зафиксировано событий, %"); axs[0].legend(fontsize=9, loc="lower left")
plt.tight_layout(); plt.savefig(f"{O}/fig5_fail.png", dpi=200); plt.close()
