# Makes the two-pass sequence for ORB-SLAM3: the video's frames listed twice,
# so the second pass can use loop closure. Usage: python3 make_twopass.py A [A2]
import os, sys

src = sys.argv[1]
dst = sys.argv[2] if len(sys.argv) > 2 else src + "2"
os.makedirs(dst, exist_ok=True)

frames = []
for line in open(os.path.join(src, "rgb.txt")):
    if line.startswith("#") or not line.strip():
        continue
    t, name = line.split()
    frames.append((float(t), name))

step = frames[1][0] - frames[0][0]
offset = frames[-1][0] + step          # second pass starts one frame after the first ends

with open(os.path.join(dst, "rgb.txt"), "w") as f:
    f.write("# color images\n# file: video twice\n# timestamp filename\n")
    for t, name in frames:
        f.write(f"{t:.6f} {name}\n")
    for t, name in frames:
        f.write(f"{t + offset:.6f} {name}\n")

link = os.path.join(dst, "rgb")
if not os.path.exists(link):
    os.symlink(os.path.abspath(os.path.join(src, "rgb")), link)
print(f"{dst}/rgb.txt: {2 * len(frames)} frames, second pass starts at {offset:.6f} s")
