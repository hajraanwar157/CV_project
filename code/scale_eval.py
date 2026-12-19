import sys, csv, os
import numpy as np, cv2, matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R, Slerp

folder, video, gt_file = sys.argv[1].rstrip('/'), sys.argv[2], sys.argv[3]
TV_W, TV_H = 89.0, 50.8
K = np.array([[1693.39, 0, 965.47], [0, 1693.71, 535.16], [0, 0, 1.0]])
DIST = np.array([0.313345, -2.085876, 0.001307, 0.000754, 4.180263])
W, H = 1920, 1080
N_VIEWS, EDGE, MIN_W, MAX_GAP_S = 8, 15, 120, 1.0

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

clicks_file = f"{folder}/tv_clicks.csv"
if not os.path.exists(clicks_file):
    cands = []
    for r in csv.DictReader(open(f"{folder}/detections.csv")):
        if r['cls'] != 'tv':
            continue
        f = int(r['frame'])
        x1, y1, x2, y2 = (float(r[k]) for k in ('x1', 'y1', 'x2', 'y2'))
        if x1 < EDGE or y1 < EDGE or x2 > W - EDGE or y2 > H - EDGE or x2 - x1 < MIN_W:
            continue
        if state.get(f) != 2 or f not in times:
            continue
        p = pose_at(times[f])
        if p is not None:
            cands.append((f, p[1], (x1, y1, x2, y2)))
    if len(cands) < 3:
        sys.exit("Too few usable TV frames.")
    C = np.array([c[1] for c in cands])
    chosen = [0]
    d = np.linalg.norm(C - C[0], axis=1)
    while len(chosen) < min(N_VIEWS, len(cands)):
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(C - C[i], axis=1))
    cap = cv2.VideoCapture(video)
    rows = []
    for n, i in enumerate(sorted(chosen)):
        f, _, (x1, y1, x2, y2) = cands[i]
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        mx, my = 0.35 * (x2 - x1) + 30, 0.35 * (y2 - y1) + 30
        X1, Y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
        X2, Y2 = int(min(W, x2 + mx)), int(min(H, y2 + my))
        fig, ax = plt.subplots(figsize=(11, 7))
        ax.imshow(cv2.cvtColor(img[Y1:Y2, X1:X2], cv2.COLOR_BGR2RGB), extent=(X1, X2, Y2, Y1))
        ax.set_title(f"View {n + 1}/{len(chosen)} (frame {f}): click TOP-LEFT, TOP-RIGHT, BOTTOM-LEFT corner of the TV\n"
                     "Right-click = undo last click.  Enter = skip this view.")
        pts = plt.ginput(3, timeout=0)
        plt.close(fig)
        if len(pts) == 3:
            rows.append([f] + [v for p in pts for v in p])
    with open(clicks_file, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "u1", "v1", "u2", "v2", "u3", "v3"])
        w.writerows(rows)

clicks = [[float(v) for v in r] for r in list(csv.reader(open(clicks_file)))[1:]]
if len(clicks) < 3:
    sys.exit("Need at least 3 clicked views. Delete tv_clicks.csv and run again.")

def corner(k):
    Cs, Ds, obs = [], [], []
    for row in clicks:
        f, u, v = int(row[0]), row[1 + 2 * k], row[2 + 2 * k]
        pz = pose_at(times[f])
        if pz is None:
            continue
        Rm, c = pz
        n = cv2.undistortPoints(np.array([[[u, v]]], np.float64), K, DIST).reshape(2)
        dvec = Rm @ np.array([n[0], n[1], 1.0])
        Cs.append(c); Ds.append(dvec / np.linalg.norm(dvec)); obs.append((Rm, c, u, v))
    if len(Cs) < 3:
        sys.exit('Fewer than 3 clicked views have a camera pose. Delete tv_clicks.csv and click again.')
    if k == 0:
        print('Clicked views with a camera pose:', len(Cs))
    C, D = np.array(Cs), np.array(Ds)
    A = len(C) * np.eye(3) - D.T @ D
    b = C.sum(0) - (D * (D * C).sum(1, keepdims=True)).sum(0)
    X = np.linalg.solve(A, b)
    errs = []
    for Rm, c, u, v in obs:
        p, _ = cv2.projectPoints((Rm.T @ (X - c)).reshape(1, 1, 3), np.zeros(3), np.zeros(3), K, DIST)
        errs.append(np.linalg.norm(p.reshape(2) - (u, v)))
    return X, float(np.median(errs))

(P1, e1), (P2, e2), (P3, e3) = corner(0), corner(1), corner(2)
s = TV_W / np.linalg.norm(P1 - P2)
h_est = s * np.linalg.norm(P1 - P3)
print(f"\nViews clicked: {len(clicks)}   corner reprojection error (px): {e1:.1f}, {e2:.1f}, {e3:.1f}")
print(f"Scale: 1 map unit = {s:.1f} cm")
print(f"Check: TV height from map = {h_est:.1f} cm, tape = {TV_H} cm, difference = {h_est - TV_H:+.1f} cm")
np.savez(f"{folder}/scale.npz", s=s, P1=P1, P2=P2, P3=P3)

objs = {r['name'].strip().lower(): np.array([float(r['x']), float(r['y']), float(r['z'])])
        for r in csv.DictReader(open(f"{folder}/objects_named.csv"))}
rows, errs, pcts = [], [], []
print(f"\n{'object':14s} {'P1 tape':>8} {'P1 map':>8} {'err':>7} {'P2 tape':>8} {'P2 map':>8} {'err':>7}  note")
for g in csv.DictReader(open(gt_file)):
    key = g['name'].strip().lower()
    t1, t2 = float(g['p1_cm']), float(g['p2_cm'])
    if key not in objs:
        print(f"{g['name']:14s} {t1:8.1f} {'-':>8} {'-':>7} {t2:8.1f} {'-':>8} {'-':>7}  NOT ON MAP")
        rows.append([g['name'], t1, '', '', t2, '', '', 'not on map'])
        continue
    m1, m2 = s * np.linalg.norm(objs[key] - P1), s * np.linalg.norm(objs[key] - P2)
    print(f"{g['name']:14s} {t1:8.1f} {m1:8.1f} {m1 - t1:+7.1f} {t2:8.1f} {m2:8.1f} {m2 - t2:+7.1f}  {g['note']}")
    rows.append([g['name'], t1, f"{m1:.1f}", f"{m1 - t1:.1f}", t2, f"{m2:.1f}", f"{m2 - t2:.1f}", g['note']])
    errs += [abs(m1 - t1), abs(m2 - t2)]
    pcts += [100 * abs(m1 - t1) / t1, 100 * abs(m2 - t2) / t2]
if errs:
    print(f"\nMean absolute error: {np.mean(errs):.1f} cm   median: {np.median(errs):.1f} cm   "
          f"max: {np.max(errs):.1f} cm   mean relative error: {np.mean(pcts):.1f}%")
with open(f"{folder}/evaluation.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["object", "p1_tape", "p1_map", "p1_err", "p2_tape", "p2_map", "p2_err", "note"])
    w.writerows(rows)
