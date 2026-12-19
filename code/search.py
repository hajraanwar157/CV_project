import sys, csv, heapq, numpy as np, matplotlib.pyplot as plt
folder, query = sys.argv[1].rstrip('/'), ' '.join(sys.argv[2:]).strip().lower()
LINK_CM, JUMP_CM = 40.0, 150.0
sc = np.load(f"{folder}/scale.npz")
s = float(sc['s']); C = [s * sc[k] for k in ('P1', 'P2', 'P3')]
objs = {r['name'].strip(): s * np.array([float(r['x']), float(r['y']), float(r['z'])])
        for r in csv.DictReader(open(f"{folder}/objects_named.csv"))}
match = [n for n in objs if n.lower() == query] or [n for n in objs if query in n.lower()]
if not match:
    sys.exit(f"'{query}' is not on the map. Objects on the map: " + ", ".join(sorted(objs)))
target = match[0]
valid = {round(float(r['timestamp']), 3) for r in csv.DictReader(open(f"{folder}/tracking_log.csv")) if r['state'] == '2'}
traj = np.loadtxt(f"{folder}/KeyFrameTrajectory.txt")
traj = traj[[round(t, 3) in valid for t in traj[:, 0]]]
up = C[0] - C[2]; up /= np.linalg.norm(up)
e1 = C[1] - C[0]; e1 -= (e1 @ up) * up; e1 /= np.linalg.norm(e1)
e2 = np.cross(up, e1)
if np.mean([(p - C[0]) @ e2 for p in objs.values()]) < 0:
    e1, e2 = -e1, -e2
fl = lambda p: np.array([(p - C[0]) @ e1, (p - C[0]) @ e2])
O = {n: fl(p) for n, p in objs.items()}
P = np.array([fl(s * p) for p in traj[:, 1:4]])
N = P[::max(1, len(P) // 500)]
D = np.linalg.norm(N[:, None] - N[None], axis=2)
adj = D < LINK_CM
for i in range(len(N) - 1):
    if D[i, i + 1] < JUMP_CM:
        adj[i, i + 1] = adj[i + 1, i] = True
start, goal = 0, int(np.argmin(np.linalg.norm(N - O[target], axis=1)))
g, prev, heap, done = {start: 0.0}, {}, [(D[start, goal], start)], set()
while heap:
    _, u = heapq.heappop(heap)
    if u in done:
        continue
    done.add(u)
    if u == goal:
        break
    for v in np.flatnonzero(adj[u]):
        nd = g[u] + D[u, v]
        if nd < g.get(v, 1e18):
            g[v], prev[v] = nd, u
            heapq.heappush(heap, (nd + D[v, goal], v))
path = [goal]
while path[-1] != start and path[-1] in prev:
    path.append(prev[path[-1]])
path = N[path[::-1]]
reached = goal in done
length = (g.get(goal, 0) + np.linalg.norm(N[goal] - O[target])) / 100
d1, d2 = np.linalg.norm(objs[target] - C[0]), np.linalg.norm(objs[target] - C[1])
print(f"Found '{target}' in recording {folder}.")
print(f"  Distance to TV top-left corner: {d1:.0f} cm, to top-right corner: {d2:.0f} cm")
print(f"  Walking route from the start of the recording: {length:.1f} m" if reached else "  No connected route found.")

fig, ax = plt.subplots(figsize=(9, 9))
ax.plot(P[:, 0], P[:, 1], color='lightgray', lw=1, label='walked area')
ax.plot([0, fl(C[1])[0]], [0, fl(C[1])[1]], 'k-', lw=5); ax.annotate("TV", (fl(C[1])[0] / 2, 0), xytext=(0, 8), textcoords='offset points')
for n, p in O.items():
    if n != target:
        ax.plot(p[0], p[1], 'o', color='gray'); ax.annotate(n, p, xytext=(5, 5), textcoords='offset points', color='gray')
if reached:
    route = np.vstack([path, O[target]])
    ax.plot(route[:, 0], route[:, 1], '-', color='tab:blue', lw=3, label=f'route ({length:.1f} m)')
ax.plot(*N[start], 's', color='tab:green', ms=11, label='start')
ax.plot(*O[target], '*', color='tab:red', ms=24, label=target)
ax.set_aspect('equal'); ax.set_xlabel('cm'); ax.set_ylabel('cm'); ax.legend()
ax.set_title(f"Search result: {target} (recording {folder})")
plt.savefig(f"{folder}/search_{target.replace(' ', '_')}.png", dpi=130); plt.show()
