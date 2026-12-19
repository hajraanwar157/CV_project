import sys, csv, numpy as np, matplotlib.pyplot as plt
folder = sys.argv[1].rstrip('/')
objs = list(csv.DictReader(open(f"{folder}/objects.csv")))
kpos = np.loadtxt(f"{folder}/KeyFrameTrajectory.txt")[:, 1:4]

print("Type the real name of each object (see objects_gallery.png).")
print("Press Enter to keep YOLO's name, or type - to delete a wrong entry.\n")
for o in objs:
    ans = input(f"  {o['obj']:>2} ({o['cls']}): ").strip()
    o['name'] = o['cls'] if ans == '' else ans
objs = [o for o in objs if o['name'] != '-']

with open(f"{folder}/objects_named.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["obj", "name", "yolo_cls", "x", "y", "z", "rays", "spread_deg", "fit", "tracks"])
    for o in objs:
        w.writerow([o['obj'], o['name'], o['cls'], o['x'], o['y'], o['z'],
                    o['rays'], o['spread_deg'], o['fit'], o['tracks']])

plt.figure(figsize=(9, 9))
plt.plot(kpos[:, 0], kpos[:, 2], color='lightgray', lw=1, label='camera path')
for o in objs:
    x, z = float(o['x']), float(o['z'])
    plt.scatter(x, z, s=40)
    plt.annotate(o['name'], (x, z), fontsize=9, xytext=(4, 4), textcoords='offset points')
plt.axis('equal'); plt.legend()
plt.title(f"Object map: {folder.split('/')[-1]}")
plt.xlabel('x'); plt.ylabel('z')
plt.savefig(f"{folder}/objects_map_named.png", dpi=130)
plt.show()
print("Saved objects_named.csv and objects_map_named.png")
