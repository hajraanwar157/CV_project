import sys, csv, subprocess
q = ' '.join(sys.argv[1:]).strip().lower()
if not q:
    sys.exit("Usage: python3 find.py <object name>")

def lookup(rec):
    names = [r['name'].strip() for r in csv.DictReader(open(f"{rec}/objects_named.csv"))]
    m = [n for n in names if n.lower() == q] or [n for n in names if q in n.lower()]
    return m[0] if m else None, names

inA, namesA = lookup("A")
inB, namesB = lookup("B")
changes = {r['object'].strip().lower(): r for r in csv.DictReader(open("changes.csv"))}

if inB:
    ch = changes.get(inB.lower())
    print(f"'{inB}' was last seen in recording B (the later recording).")
    if ch and ch['system'] == 'moved':
        print(f"  It has moved {ch['shift_cm']} cm since recording A.")
    elif ch and ch['system'] == 'unchanged':
        print(f"  It is in the same place as in recording A (shift {ch['shift_cm']} cm).")
    elif not inA:
        print("  It was not found in recording A.")
    rec, name = "B", inB
elif inA:
    print(f"'{inA}' was not seen in recording B. It was last seen in recording A.")
    print("  It was probably removed from the room.")
    rec, name = "A", inA
else:
    sys.exit(f"'{q}' is not on either map. Known objects: " + ", ".join(sorted(set(namesA) | set(namesB))))

subprocess.run([sys.executable, "search.py", rec, name])
