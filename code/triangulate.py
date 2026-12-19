import sys, csv, collections
import numpy as np, cv2, matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R, Slerp

folder = sys.argv[1].rstrip('/')
K = np.array([[1693.39, 0, 965.47], [0, 1693.71, 535.16], [0, 0, 1.0]])
DIST = np.array([0.313345, -2.085876, 0.001307, 0.000754, 4.180263])
W, H = 1920, 1080
CLASS_MAP = {"laptop": "laptop", "backpack": "backpack", "handbag": "handbag", "suitcase": "suitcase",
             "remote": "remote", "bottle": "bottle", "chair": "chair", "cell phone": "phone",
             "tv": "tv", "bowl": "basket", "book": "book", "dining table": "table", "bed": "bed"}
GROUP = {"phone": "remote", "handbag": "backpack", "suitcase": "backpack"}
ONE_PER_ROOM = {"bed"}
MIN_FRAMES, MIN_RAYS, MIN_SPREAD_DEG = 30, 5, 4.0
MAX_GAP_S, EDGE_PX = 1.0, 8
SELF_MIN, MERGE_MIN, PAIR_FRAC, BOX_PAD, MIN_PAD_PX = 0.6, 0.7, 0.5, 0.10, 20
grp = lambda c: GROUP.get(c, c)

times = {}
for line in open(f"{folder}/rgb.txt"):
    if line.startswith('#') or not line.strip():
        continue
    t, name = line.split()
    times[int(name.split('/')[-1][:6])] = float(t)
state = {int(r['frame']): int(r['state']) for r in csv.DictReader(open(f"{folder}/tracking_log.csv"))}

kf = np.loadtxt(f"{folder}/KeyFrameTrajectory.txt")
kf = kf[np.argsort(kf[:, 0])]
kt, kpos = kf[:, 0], kf[:, 1:4]

def pose_at(t):
    j = int(np.argmin(np.abs(kt - t)))
    if abs(kt[j] - t) < 1e-4:
        return R.from_quat(kf[j, 4:8]).as_matrix(), kpos[j]
    i = int(np.searchsorted(kt, t))
    if i == 0 or i == len(kt) or kt[i] - kt[i - 1] > MAX_GAP_S:
        return None
    s = (t - kt[i - 1]) / (kt[i] - kt[i - 1])
    rot = Slerp([0, 1], R.from_quat(kf[i - 1:i + 1, 4:8]))(s)
    return rot.as_matrix(), (1 - s) * kpos[i - 1] + s * kpos[i]

tracks = collections.defaultdict(list)
for r in csv.DictReader(open(f"{folder}/detections.csv")):
    cls = CLASS_MAP.get(r['cls'])
    if cls is None:
        continue
    x1, y1, x2, y2 = (float(r[k]) for k in ('x1', 'y1', 'x2', 'y2'))
    if x1 < EDGE_PX or y1 < EDGE_PX or x2 > W - EDGE_PX or y2 > H - EDGE_PX:
        continue
    tracks[int(r['track_id'])].append((int(r['frame']), cls, x1, y1, x2, y2))

def triangulate(C, D):
    keep = np.ones(len(C), bool)
    for _ in range(3):
        c, d = C[keep], D[keep]
        A = len(c) * np.eye(3) - d.T @ d
        b = c.sum(0) - (d * (d * c).sum(1, keepdims=True)).sum(0)
        X = np.linalg.solve(A, b)
        v = X - C
        depth = (v * D).sum(1)
        res = np.linalg.norm(v - depth[:, None] * D, axis=1)
        med = np.median(res[keep])
        keep = (depth > 0) & (res <= max(2.5 * med, 1e-6))
        if keep.sum() < MIN_RAYS:
            return None
    u = C[keep] - X
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    m = u.mean(0); m /= np.linalg.norm(m)
    spread = 2 * np.degrees(np.arccos(np.clip(u @ m, -1, 1))).max()
    return X, int(keep.sum()), spread

def consistency(X, C, Rm, B):
    Xc = np.einsum('nji,nj->ni', Rm, X - C)
    z = Xc[:, 2]
    ok = z > 1e-6
    xn = np.where(ok, Xc[:, 0] / np.where(ok, z, 1), 9)
    yn = np.where(ok, Xc[:, 1] / np.where(ok, z, 1), 9)
    ok &= (np.abs(xn) < 0.7) & (np.abs(yn) < 0.45)
    inside = np.zeros(len(C), bool)
    if ok.any():
        p, _ = cv2.projectPoints(Xc[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, DIST)
        p = p.reshape(-1, 2)
        b = B[ok]
        pw = np.maximum(BOX_PAD * (b[:, 2] - b[:, 0]), MIN_PAD_PX)
        ph = np.maximum(BOX_PAD * (b[:, 3] - b[:, 1]), MIN_PAD_PX)
        inside[ok] = ((p[:, 0] > b[:, 0] - pw) & (p[:, 0] < b[:, 2] + pw) &
                      (p[:, 1] > b[:, 1] - ph) & (p[:, 1] < b[:, 3] + ph))
    return inside.mean()

def solve(c):
    out = triangulate(c["C"], c["D"])
    if out is None:
        return None
    return out + (consistency(out[0], c["C"], c["R"], c["B"]),)

status, tcls, nfr, cand = {}, {}, {}, []
for tid, obs in tracks.items():
    if len(obs) < MIN_FRAMES:
        continue
    cls = collections.Counter(o[1] for o in obs).most_common(1)[0][0]
    tcls[tid], nfr[tid] = cls, len(obs)
    Cs, Rs, Bs = [], [], []
    for f, _, x1, y1, x2, y2 in obs:
        if state.get(f) != 2 or f not in times:
            continue
        p = pose_at(times[f])
        if p is None:
            continue
        Rs.append(p[0]); Cs.append(p[1]); Bs.append((x1, y1, x2, y2))
    if len(Cs) < MIN_RAYS:
        status[tid] = "dropped: no SLAM pose"
        continue
    Cs, Rs, Bs = np.array(Cs), np.array(Rs), np.array(Bs)
    ctr = np.c_[(Bs[:, 0] + Bs[:, 2]) / 2, (Bs[:, 1] + Bs[:, 3]) / 2]
    n = cv2.undistortPoints(ctr.reshape(-1, 1, 2), K, DIST).reshape(-1, 2)
    dc = np.hstack([n, np.ones((len(n), 1))])
    dc /= np.linalg.norm(dc, axis=1, keepdims=True)
    cand.append({"cls": cls, "votes": collections.Counter({cls: len(Cs)}), "tids": [tid],
                 "C": Cs, "R": Rs, "B": Bs, "D": np.einsum('nij,nj->ni', Rs, dc)})

clusters = []
for c in cand:
    s, tid = solve(c), c["tids"][0]
    if s is None:
        status[tid] = "dropped: rays disagree"
    elif s[2] < MIN_SPREAD_DEG:
        status[tid] = f"dropped: angle {s[2]:.1f} deg"
    elif s[3] < SELF_MIN:
        status[tid] = f"dropped: fit {s[3]:.2f}"
    else:
        c.update(X=s[0], rays=s[1], spread=s[2], cons=s[3])
        clusters.append(c)

extent = np.linalg.norm(np.ptp(kpos, axis=0))
pair_max = PAIR_FRAC * extent
while True:
    pairs = sorted((np.linalg.norm(a["X"] - b["X"]), i, j)
                   for i, a in enumerate(clusters) for j, b in enumerate(clusters)
                   if i < j and grp(a["cls"]) == grp(b["cls"]) and np.linalg.norm(a["X"] - b["X"]) < pair_max)
    merged = False
    for _, i, j in pairs:
        a, b = clusters[i], clusters[j]
        votes = a["votes"] + b["votes"]
        m = {"cls": votes.most_common(1)[0][0], "votes": votes, "tids": a["tids"] + b["tids"],
             **{k: np.concatenate([a[k], b[k]]) for k in ("C", "R", "B", "D")}}
        s = solve(m)
        if s is None:
            continue
        fa = consistency(s[0], a["C"], a["R"], a["B"])
        fb = consistency(s[0], b["C"], b["R"], b["B"])
        if min(fa, fb) < MERGE_MIN:
            continue
        m.update(X=s[0], rays=s[1], spread=s[2], cons=s[3])
        clusters[i] = m
        clusters.pop(j)
        merged = True
        break
    if not merged:
        break

for cls in ONE_PER_ROOM:
    group = [c for c in clusters if c["cls"] == cls]
    if len(group) > 1:
        best = max(group, key=lambda c: c["rays"] * c["cons"])
        for c in group:
            if c is not best:
                for t in c["tids"]:
                    status[t] = f"dropped: extra {cls}"
        clusters = [c for c in clusters if c["cls"] != cls or c is best]

clusters.sort(key=lambda c: (c["cls"], -c["rays"]))
print(f"{'obj':>3}  {'class':8s} {'x':>7} {'y':>7} {'z':>7}  {'rays':>5} {'angle':>6} {'fit':>5}  tracks")
with open(f"{folder}/objects.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["obj", "cls", "x", "y", "z", "rays", "spread_deg", "fit", "tracks"])
    for k, c in enumerate(clusters):
        x, y, z = c["X"]
        tl = " ".join(map(str, c["tids"]))
        for t in c["tids"]:
            status[t] = f"obj {k}"
        wr.writerow([k, c["cls"], f"{x:.4f}", f"{y:.4f}", f"{z:.4f}", c["rays"],
                     f"{c['spread']:.1f}", f"{c['cons']:.2f}", tl])
        print(f"{k:>3}  {c['cls']:8s} {x:7.3f} {y:7.3f} {z:7.3f}  {c['rays']:>5} "
              f"{c['spread']:6.1f} {c['cons']:5.2f}  {tl}")

with open(f"{folder}/tracks_status.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["tid", "cls", "frames", "status"])
    for t in sorted(status):
        wr.writerow([t, tcls[t], nfr[t], status[t]])
big_drops = [t for t in status if status[t].startswith("dropped") and nfr[t] >= 100]
print(f"\nLong tracks dropped (100+ frames): {len(big_drops)}")
for t in sorted(big_drops, key=lambda t: -nfr[t]):
    print(f"  track {t:>4} {tcls[t]:8s} {nfr[t]:>5} frames  {status[t]}")

plt.figure(figsize=(9, 9))
plt.plot(kpos[:, 0], kpos[:, 2], color='lightgray', lw=1, label='camera path')
for k, c in enumerate(clusters):
    plt.scatter(c["X"][0], c["X"][2], s=40)
    plt.annotate(f"{k}:{c['cls']}", (c["X"][0], c["X"][2]), fontsize=8,
                 xytext=(4, 4), textcoords='offset points')
plt.axis('equal'); plt.legend()
plt.title(f"Object map from above: {folder.split('/')[-1]} (unknown scale)")
plt.xlabel('x'); plt.ylabel('z')
plt.savefig(f"{folder}/objects_map.png", dpi=130)
plt.show()
