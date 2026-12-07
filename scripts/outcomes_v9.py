import glob
import json
import sys
from collections import Counter

planes = sys.argv[1:] or ["t6texan2", "c172p_rc"]

for group in ("control", "memory8"):
    for plane in planes:
        total = Counter()
        for path in glob.glob(f"memexp_results_v8_{group}_v9strict_s*.json"):
            data = next(iter(json.load(open(path)).values()))  # drop the label
            for split in ("train_planes", "test_planes"):
                total.update(data.get(split, {}).get(plane, {}).get("outcomes", {}))
        n = sum(total.values())
        print(f"{group:<8}{plane:<10}n={n}  " +
              "  ".join(f"{k} {v / n:.0%}" for k, v in total.most_common()))