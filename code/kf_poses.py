import sys, csv, numpy as np
X = sys.argv[1]
home = '/home/hajraanwar157'
rows = [l.split() for l in open(f'{home}/cv_project/{X}/rgb.txt') if l.strip() and not l.startswith('#')]
N, T = len(rows), float(rows[-1][0]) + 1 / 30
kf = np.loadtxt(f'{home}/cv_project/{X}2/KeyFrameTrajectory.txt')
kf[:, 0] = np.where(kf[:, 0] >= T - 1e-6, kf[:, 0] - T, kf[:, 0])
kf = kf[np.argsort(kf[:, 0])]
kf = kf[np.r_[True, np.diff(kf[:, 0]) > 1e-3]]
np.savetxt(f'{home}/cv_project/{X}/KeyFrameTrajectory.txt', kf, fmt='%.7f')
log = list(csv.DictReader(open(f'{home}/cv_project/{X}2/tracking_log.csv')))
ok = 0
with open(f'{home}/cv_project/{X}/tracking_log.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['frame', 'timestamp', 'state'])
    for r in log:
        i = int(r['frame'])
        if i >= N:
            w.writerow([i - N, f"{float(r['timestamp']) - T:.6f}", r['state']])
            ok += r['state'] == '2'
gaps = np.diff(kf[:, 0])
print(f"keyframes: {len(kf)}   gaps over 1 s: {(gaps > 1).sum()}   second pass tracked OK: {100 * ok / N:.1f}%")
