import json

fname = "20260326_130226_gen_batch5_epoch3_llama3.json"
with open(fname, "r") as f:
    templates = json.load(f)
    f.close()
res = ""
prefix = fname.split(".json")[0]
for i, t in enumerate(templates):
    res += f"Answer #{i}\n" + t + "\n\n\n"

with open(prefix + f"_reports.txt", "w") as f:
    f.write(res)
    f.close()
