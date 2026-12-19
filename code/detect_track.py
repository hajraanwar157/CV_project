import sys, csv, collections
from ultralytics import YOLO

video, out_csv = sys.argv[1], sys.argv[2]
model = YOLO("yolo11m.pt")          # downloads automatically the first time

stats = collections.defaultdict(lambda: {"cls": "", "n": 0, "first": None, "last": None})
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"])
    results = model.track(source=video, stream=True, persist=True, tracker="bytetrack.yaml",
                          imgsz=1280, conf=0.3, verbose=False)
    for i, r in enumerate(results):
        if r.boxes is None or r.boxes.id is None:
            continue
        for box, tid, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                                  r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
            name = model.names[c]
            w.writerow([i, tid, name, f"{p:.3f}", *[f"{v:.1f}" for v in box]])
            s = stats[tid]; s["cls"] = name; s["n"] += 1
            s["first"] = i if s["first"] is None else s["first"]; s["last"] = i
        if i % 500 == 0:
            print("frame", i)

print("\nTracks seen in at least 30 frames:")
print(f"{'id':>4}  {'class':14s} {'frames':>6}  {'first':>6}  {'last':>6}")
for tid, s in sorted(stats.items(), key=lambda kv: -kv[1]["n"]):
    if s["n"] >= 30:
        print(f"{tid:>4}  {s['cls']:14s} {s['n']:>6}  {s['first']:>6}  {s['last']:>6}")
