import cv2, os, sys

video, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(f"{out_dir}/rgb", exist_ok=True)
cap = cv2.VideoCapture(video)
lines, i = [], 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    small = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
    name = f"rgb/{i:06d}.jpg"
    cv2.imwrite(f"{out_dir}/{name}", small, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lines.append(f"{t:.6f} {name}")
    i += 1
with open(f"{out_dir}/rgb.txt", "w") as f:
    f.write("# color images\n# file: video\n# timestamp filename\n")
    f.write("\n".join(lines) + "\n")
print("Frames written:", i)
