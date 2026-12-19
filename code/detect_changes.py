import csv, itertools, numpy as np, matplotlib.pyplot as plt
INLIER_CM, MOVED_CM = 30.0, 40.0
LARGE = {'bed': 100.0}
REFERENCE = {'tv'}
TRUE_MOVED, TRUE_REMOVED, TRUE_ADDED = {"bag", "laptop", "book", "mobile"}, {"basket", "water bottle"}, set()

def load(f):
    sc = np.load(f"{f}/scale.npz")
    s = float(sc['s'])
    objs = {r['name'].strip(): s * np.array([float(r['x']), float(r['y']), float(r['z'])])
            for r in csv.DictReader(open(f"{f}/objects_named.csv"))}
    objs = {k: v for k, v in objs.items() if k not in REFERENCE}
    return objs, [s * sc[k] for k in ('P1', 'P2', 'P3')]

A, CA = load('A'); B, CB = load('B')
common = sorted(set(A) & set(B))
PA = np.array(CA + [A[n] for n in common]); PB = np.array(CB + [B[n] for n in common])

def kabsch(X, Y):
    cx, cy = X.mean(0), Y.mean(0)
    U, S, Vt = np.linalg.svd((X - cx).T @ (Y - cy))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    Rm = Vt.T @ D @ U.T
    return Rm, cy - Rm @ cx

best = None
for tri in itertools.combinations(range(len(PA)), 3):
    X = PB[list(tri)]
    if np.linalg.svd(X - X.mean(0), compute_uv=False)[1] < 10:
        continue
    Rm, t = kabsch(X, PA[list(tri)])
    res = np.linalg.norm(PB @ Rm.T + t - PA, axis=1)
    inl = res < INLIER_CM
    key = (inl.sum(), -res[inl].sum())
    if best is None or key > best[0]:
        best = (key, inl)
inl = best[1]
for _ in range(3):
    Rm, t = kabsch(PB[inl], PA[inl])
    res = np.linalg.norm(PB @ Rm.T + t - PA, axis=1)
    inl = res < INLIER_CM
Bal = {n: Rm @ p + t for n, p in B.items()}
print(f"Alignment used {inl.sum()} of {len(PA)} matching points; their mean residual is {res[inl].mean():.1f} cm")
print(f"TV corner residuals after alignment (cm): {res[0]:.1f}, {res[1]:.1f}, {res[2]:.1f}\n")

rows = []
for n in common:
    d = np.linalg.norm(Bal[n] - A[n])
    rows.append((n, "moved" if d > LARGE.get(n, MOVED_CM) else "unchanged", d))
rows += [(n, "removed", None) for n in sorted(set(A) - set(B))]
rows += [(n, "new in B", None) for n in sorted(set(B) - set(A))]
truth = lambda n: "moved" if n in TRUE_MOVED else "removed" if n in TRUE_REMOVED else "new in B" if n in TRUE_ADDED else "unchanged"
ok = 0
print(f"{'object':14s} {'system says':12s} {'shift (cm)':>10}  {'truth':10s} result")
with open("changes.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["object", "system", "shift_cm", "truth", "correct"])
    for n, st, d in rows:
        tr = truth(n); c = st == tr; ok += c
        ds = f"{d:.0f}" if d is not None else "-"
        print(f"{n:14s} {st:12s} {ds:>10}  {tr:10s} {'correct' if c else 'WRONG'}")
        w.writerow([n, st, ds, tr, c])
print(f"\nCorrect: {ok} of {len(rows)}")

up = CA[0] - CA[2]; up = up / np.linalg.norm(up)
e1 = CA[1] - CA[0]; e1 = e1 - (e1 @ up) * up; e1 = e1 / np.linalg.norm(e1)
e2 = np.cross(up, e1)
if np.mean([(p - CA[0]) @ e2 for p in A.values()]) < 0:
    e1, e2 = -e1, -e2
Q, origin = np.array([e1, up, e2]), CA[0].copy()
A = {n: Q @ (p - origin) for n, p in A.items()}
Bal = {n: Q @ (p - origin) for n, p in Bal.items()}
CA = [Q @ (c - origin) for c in CA]
fig, ax = plt.subplots(figsize=(10, 9))
ax.plot([CA[0][0], CA[1][0]], [CA[0][2], CA[1][2]], 'k-', lw=5)
ax.annotate("TV", ((CA[0][0] + CA[1][0]) / 2, (CA[0][2] + CA[1][2]) / 2), xytext=(6, 6), textcoords='offset points')
for n, st, d in rows:
    if st == "unchanged":
        ax.plot(A[n][0], A[n][2], 'o', color='gray'); ax.annotate(n, (A[n][0], A[n][2]), xytext=(5, 5), textcoords='offset points', color='gray')
    elif st == "moved":
        ax.annotate("", xy=(Bal[n][0], Bal[n][2]), xytext=(A[n][0], A[n][2]), arrowprops=dict(arrowstyle="->", color="tab:blue", lw=2))
        ax.plot(A[n][0], A[n][2], 'o', mfc='none', color='tab:blue'); ax.plot(Bal[n][0], Bal[n][2], 'o', color='tab:blue')
        ax.annotate(f"{n} ({d:.0f} cm)", (Bal[n][0], Bal[n][2]), xytext=(5, 5), textcoords='offset points', color='tab:blue')
    elif st == "removed":
        ax.plot(A[n][0], A[n][2], 'x', color='tab:red', ms=11, mew=3); ax.annotate(n + " (removed)", (A[n][0], A[n][2]), xytext=(6, 5), textcoords='offset points', color='tab:red')
    else:
        ax.plot(Bal[n][0], Bal[n][2], '+', color='tab:green', ms=13, mew=3); ax.annotate(n + " (new in B)", (Bal[n][0], Bal[n][2]), xytext=(6, 5), textcoords='offset points', color='tab:green')
ax.set_aspect('equal'); ax.set_xlabel('cm'); ax.set_ylabel('cm')
ax.set_title("Detected changes from arrangement A to B (top view)")
plt.savefig("changes_map.png", dpi=130); plt.show()
