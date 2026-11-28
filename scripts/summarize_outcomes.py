import json, glob, re, collections

PATTERN = "memexp_results_v8_*_v8hid_s*.json"
PLANE = "Camel"   # change to any plane name

totals = collections.defaultdict(collections.Counter)
for path in sorted(glob.glob(PATTERN)):
    run = re.search(r"(control|memory8)", path).group(1)
    data = json.load(open(path))[run]
    for group in ("train_planes", "test_planes"):
        if PLANE in data[group]:
            totals[run].update(data[group][PLANE]["outcomes"])

for run, counts in totals.items():
    n = sum(counts.values())
    print(run, {k: f"{v} ({100 * v / n:.0f}%)" for k, v in counts.most_common()})