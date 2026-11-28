import json, glob, re, collections, statistics as st

PATTERN = "memexp_results_v8_*_v8hid_s*.json"  # v7: "logs/eval/memexp_v7_*_s*.json"

rows = collections.defaultdict(lambda: collections.defaultdict(dict))
for path in sorted(glob.glob(PATTERN)):
    run, seed = re.search(r"(control|memory8).*?_s(\d+)\.json$", path).groups()
    data = json.load(open(path))[run]
    for group in ("train_planes", "test_planes"):
        for plane, r in data[group].items():
            rows[(group[:-7], plane)][run][int(seed)] = r["recovered"]

print(f"{'plane':18s} {'control (per seed)':28s} {'mean':>5s}   {'memory8 (per seed)':28s} {'mean':>5s}")
for (group, plane), runs in rows.items():
    cells = []
    for run in ("control", "memory8"):
        v = [runs[run][s] for s in sorted(runs[run])]
        cells.append(f"{str(v):28s} {st.mean(v):5.1f}")
    print(f"{plane + ' (' + group + ')':18s} {cells[0]}   {cells[1]}")