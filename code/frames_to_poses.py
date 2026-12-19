import sys, csv, numpy as np
from scipy.spatial.transform import Rotation as R
X = sys.argv[1]
POS_PCT = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
ROT_DEG = 1.5
MAX_FRAME = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
home = '/home/hajraanwar157'
rows = [l.split() for l in open(f'{home}/cv_project/{X}/rgb.txt') if l.strip() and not l.startswith('#')]
t1 = np.array([float(r[0]) for r in rows])
N, T = len(t1), t1[-1] + 1 / 30
t2 = np.r_[t1, t1 + T]
tr = np.loadtxt(f'{home}/cv_project/{X}2/CameraTrajectory.txt')
ts = tr[:, 0] / 1e9 if tr[:, 0].max() > 100 * t2[-1] else tr[:, 0]
idx = np.clip(np.searchsorted(t2, ts), 1, len(t2) - 1)
idx = np.where(np.abs(t2[idx - 1] - ts) < np.abs(t2[idx] - ts), idx - 1, idx)
state = {int(r['frame']): int(r['state']) for r in csv.DictReader(open(f'{home}/cv_project/{X}2/tracking_log.csv'))}
p1, p2 = {}, {}
for j, t, row in zip(idx, ts, tr):
    if abs(t2[j] - t) > 0.01 or state.get(int(j)) != 2:
        continue
    if j >= N:
        p2[int(j - N)] = row[1:8]
    else:
        p1[int(j)] = row[1:8]
allpos = np.array([v[:3] for v in list(p1.values()) + list(p2.values())])
extent = np.linalg.norm(np.ptp(allpos, axis=0))
both = np.array(sorted(set(p1) & set(p2)))
A1 = np.array([p1[f] for f in both]); A2 = np.array([p2[f] for f in both])
dpos = 100 * np.linalg.norm(A1[:, :3] - A2[:, :3], axis=1) / extent
drot = np.degrees((R.from_quat(A1[:, 3:]).inv() * R.from_quat(A2[:, 3:])).magnitude())
print(f"pass 1 poses: {len(p1)}   pass 2 poses: {len(p2)}   in both: {len(both)}")
print(f"{'frames':>11}  {'both':>5}  {'pos diff %':>10}  {'rot diff deg':>12}")
for a in range(0, N, 500):
    m = (both >= a) & (both < a + 500)
    if m.any():
        print(f"{a:5d}-{min(a + 499, N - 1):5d}  {m.sum():5d}  {np.median(dpos[m]):10.2f}  {np.median(drot[m]):12.2f}")
agree = (dpos < POS_PCT) & (drot < ROT_DEG)
keep = both[agree & (both < MAX_FRAME)]
out = np.array([np.r_[t1[f], p2[f]] for f in keep])
np.savetxt(f'{home}/cv_project/{X}/KeyFrameTrajectory.txt', out, fmt='%.7f')
ks = set(keep.tolist())
with open(f'{home}/cv_project/{X}/tracking_log.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['frame', 'timestamp', 'state'])
    for f in range(N):
        w.writerow([f, f"{t1[f]:.6f}", 2 if f in ks else 0])
print(f"frames kept (passes agree within {POS_PCT}% and {ROT_DEG} deg): {len(keep)} of {N} ({100 * len(keep) / N:.1f}%)")
