import csv
# Everything physically in the room in each recording. Edit if anything is wrong.
ROOM_A = ["bed", "chair", "tv", "coffee table", "left drawer", "right drawer", "laptop", "bag",
          "TV remote", "AC remote", "book", "water bottle", "basket", "mobile", "hair spray",
          "pouch", "airpods", "tissue box", "shoes", "cotton buds box"]
ROOM_B = [o for o in ROOM_A if o not in ("basket", "water bottle")]
# Objects with no matching class among YOLO's 80 classes, so they cannot be detected.
NO_CLASS = {"airpods", "tissue box", "shoes", "cotton buds box"}

with open("found_missed.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["recording", "object", "result"])
    for rec, room in (("A", ROOM_A), ("B", ROOM_B)):
        on_map = {r['name'].strip().lower() for r in csv.DictReader(open(f"{rec}/objects_named.csv"))}
        found = [o for o in room if o.lower() in on_map]
        missed = [o for o in room if o.lower() not in on_map and o not in NO_CLASS]
        undet = [o for o in room if o in NO_CLASS]
        extra = sorted(on_map - {o.lower() for o in room})
        det = len(room) - len(undet)
        print(f"Recording {rec}: {len(room)} objects in the room, {det} detectable by YOLO")
        print(f"  found:              {len(found):2d} of {det} detectable ({100 * len(found) / det:.0f}%)  {', '.join(found)}")
        print(f"  missed:             {len(missed):2d}  {', '.join(missed)}")
        print(f"  no YOLO class:      {len(undet):2d}  {', '.join(undet)}")
        print(f"  false (not in room): {len(extra):2d}  {', '.join(extra)}\n")
        for o in found:  w.writerow([rec, o, "found"])
        for o in missed: w.writerow([rec, o, "missed"])
        for o in undet:  w.writerow([rec, o, "no YOLO class"])
        for o in extra:  w.writerow([rec, o, "false detection"])
