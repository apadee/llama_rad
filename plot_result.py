import json

fname = "20260326_110005_gen_batch4_epoch3_llama3T0.1.json"
with open(fname, "r") as f:
    templates = json.load(f)
    f.close()
tl = []
for i, t in enumerate(templates):
    print("\nTemplate #" + str(i))
    ptl = tl
    tl = t.splitlines()
    for l in [x for x in tl if x not in ptl]:
        print("+\t" + l)
    for l in [x for x in ptl if x not in tl]:
        print("-\t" + l)

prefix = fname.split(".json")[0]
with open(prefix + "_first.txt", "w") as f:
    f.write(templates[0])
    f.close()

with open(prefix + "_last.txt", "w") as f:
    f.write(templates[-1])
    f.close()