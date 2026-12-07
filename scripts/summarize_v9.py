import glob
import json
import statistics as st


def load(group):
    """Return {plane: [recovered per seed]} for one group."""
    runs = {}
    for path in sorted(glob.glob(f"memexp_results_v8_{group}_v9strict_s*.json")):
        data = next(iter(json.load(open(path)).values()))  # drop the label
        for split in ("train_planes", "test_planes"):
            for plane, res in data.get(split, {}).items():
                runs.setdefault(plane, []).append(res["recovered"])
    return runs


control, memory = load("control"), load("memory8")

print(f"{'plane':<18}{'control':>16}{'memory8':>16}{'diff':>8}")
for plane in control:
    c, m = control[plane], memory.get(plane, [])
    if not m:
        continue
    fmt = lambda v: f"{st.mean(v):.0f} ({min(v)}-{max(v)})"
    print(f"{plane:<18}{fmt(c):>16}{fmt(m):>16}{st.mean(m) - st.mean(c):>8.0f}")