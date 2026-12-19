import sys, csv, cv2, numpy as np, matplotlib.pyplot as plt
folder, video = sys.argv[1].rstrip('/'), sys.argv[2]
objs = list(csv.DictReader(open(f"{folder}/objects.csv")))
tid2obj = {int(t): o['obj'] for o in objs for t in o['tracks'].split()}
best = {}
for r in csv.DictReader(open(f"{folder}/detections.csv")):
    t = int(r['track_id'])
    if t not in tid2obj:
        continue
    x1, y1, x2, y2 = (float(r[k]) for k in ('x1', 'y1', 'x2', 'y2'))
    area, k = (x2 - x1) * (y2 - y1), tid2obj[t]
    if k not in best or area > best[k][0]:
        best[k] = (area, int(r['frame']), x1, y1, x2, y2)
cap = cv2.VideoCapture(video)
cols = 5
rows = (len(objs) + cols - 1) // cols
fig, axs = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
for ax in np.ravel(axs):
    ax.axis('off')
for ax, o in zip(np.ravel(axs), objs):
    _, f, x1, y1, x2, y2 = best[o['obj']]
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    if not ok:
        continue
    mx, my = 0.3 * (x2 - x1) + 20, 0.3 * (y2 - y1) + 20
    X1, Y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    X2, Y2 = int(min(img.shape[1], x2 + mx)), int(min(img.shape[0], y2 + my))
    crop = img[Y1:Y2, X1:X2].copy()
    cv2.rectangle(crop, (int(x1 - X1), int(y1 - Y1)), (int(x2 - X1), int(y2 - Y1)), (0, 255, 0), 3)
    ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{o['obj']}: {o['cls']}  (frame {f})", fontsize=9)
plt.tight_layout()
plt.savefig(f"{folder}/objects_gallery.png", dpi=110)
plt.show()
