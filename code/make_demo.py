import cv2, csv, os, subprocess, zlib, numpy as np
from collections import defaultdict

W, H, FPS = 1280, 720, 15
FONT = cv2.FONT_HERSHEY_SIMPLEX
class Pipe:
    def __init__(self):
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,setsar=1",
            "-c:v", "libx264", "-crf", "28", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart", "demo.mp4"], stdin=subprocess.PIPE)
    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())
    def release(self):
        self.p.stdin.close()
        self.p.wait()
out = Pipe()

def text_c(img, t, y, scale, color=(30, 30, 30), th=2):
    (w, _), _ = cv2.getTextSize(t, FONT, scale, th)
    cv2.putText(img, t, ((W - w) // 2, y), FONT, scale, color, th, cv2.LINE_AA)

def hold(img, sec):
    for _ in range(int(sec * FPS)):
        out.write(img)

def card(lines, sec):
    img = np.full((H, W, 3), 255, np.uint8)
    y = H // 2 - 35 * (len(lines) - 1)
    for t, s in lines:
        text_c(img, t, y, s)
        y += 70
    hold(img, sec)

def bar(img, caption):
    cv2.rectangle(img, (0, 0), (W, 60), (40, 40, 40), -1)
    text_c(img, caption, 40, 0.8, (255, 255, 255), 2)

def picture(path, caption, sec):
    if not os.path.exists(path):
        print("skipping missing image:", path)
        return
    im = cv2.imread(path)
    s = min(W / im.shape[1], (H - 60) / im.shape[0])
    im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    canvas = np.full((H, W, 3), 255, np.uint8)
    y0, x0 = 60 + (H - 60 - im.shape[0]) // 2, (W - im.shape[1]) // 2
    canvas[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
    bar(canvas, caption)
    hold(canvas, sec)

def colour(name):
    hue = zlib.crc32(name.encode()) % 180
    return cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()

def clip(rec, video, last_frame, length=750, step=2):
    names = {}
    for r in csv.DictReader(open(f"{rec}/objects_named.csv")):
        for t in r["tracks"].split():
            names[int(t)] = r["name"]
    boxes = defaultdict(list)
    for r in csv.DictReader(open(f"{rec}/detections.csv")):
        t, f = int(r["track_id"]), int(r["frame"])
        if t in names and f < last_frame:
            boxes[f].append((names[t], [float(r[k]) for k in ("x1", "y1", "x2", "y2")]))
    best, start = -1, 0
    for s0 in range(0, max(1, last_frame - length), 150):
        n = len({nm for f in range(s0, s0 + length) for nm, _ in boxes.get(f, [])})
        if n > best:
            best, start = n, s0
    print(f"video clip from recording {rec}: frames {start}-{start + length}, {best} named objects")
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for f in range(start, start + length):
        ok, fr = cap.read()
        if not ok:
            break
        if (f - start) % step:
            continue
        sx, sy = W / fr.shape[1], H / fr.shape[0]
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        for name, (x1, y1, x2, y2) in boxes.get(f, []):
            c = colour(name)
            p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
            cv2.rectangle(fr, p1, p2, c, 3)
            (tw, th), _ = cv2.getTextSize(name, FONT, 0.7, 2)
            lx = min(max(p1[0], 0), W - tw - 8)
            top = p1[1] - th - 10 if p1[1] - th - 10 >= 62 else max(p1[1], 62)
            cv2.rectangle(fr, (lx, top), (lx + tw + 8, top + th + 10), c, -1)
            cv2.putText(fr, name, (lx + 4, top + th + 4), FONT, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        bar(fr, f"Recording {rec}: YOLO11 + ByteTrack detections, named after 3D merging (2x speed)")
        out.write(fr)
    cap.release()

card([("Where Did I Leave It?", 1.6), ("Finding objects in a room from one phone video", 0.9),
      ("CS-867 Computer Vision - Semester Project", 0.7)], 4)
card([("Step 1: detect and track objects in the video", 1.0)], 2)
clip("A", "videos/A.mov", 6000)
card([("Step 2: camera path (ORB-SLAM3) + triangulation", 1.0),
      ("= every object placed in 3D, scaled to centimetres", 0.9)], 3)
picture("A/objects_map_named.png", "Object map, recording A (original layout)", 5)
picture("B/objects_map_named.png", "Object map, recording B (after changes)", 5)
card([("Step 3: what changed between the two recordings?", 1.0)], 2)
picture("changes_map.png", "Detected changes: blue = moved, red = removed (all 6 real changes found)", 7)
card([("Step 4: search an object by name", 1.0)], 2)
picture("A/search_laptop.png", "Search 'laptop' in recording A: on the bed", 4)
picture("B/search_laptop.png", "Search 'laptop' in recording B: moved 205 cm to the chair", 4)
picture("B/search_mobile.png", "Search 'mobile' in recording B: on the coffee table", 4)
card([("Results", 1.4),
      ("Position error: median 9.5 cm (A), 2.6 cm (B) at 1.4-3.7 m", 0.85),
      ("Objects found: 11/16 (A), 13/14 (B), no false detections", 0.85),
      ("Changes: 6 of 6 real changes detected", 0.85),
      ("Scale check: TV height 50.9 cm vs 50.8 cm on tape", 0.85)], 7)
out.release()

print(f"demo.mp4 written: {os.path.getsize('demo.mp4') / 1e6:.1f} MB")
