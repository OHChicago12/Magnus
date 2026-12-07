import json
import sys


def flatten(obj, prefix=""):
    """Turn nested JSON into {"a.b.c": number} for numeric values only."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(obj, list):
        if obj and all(isinstance(x, (int, float)) for x in obj):
            out[prefix.rstrip(".")] = sum(obj) / len(obj)
        else:
            for i, v in enumerate(obj):
                out.update(flatten(v, f"{prefix}{i}."))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix.rstrip(".")] = obj
    return out


def load(path):
    data = json.load(open(path))
    if len(data) == 1:  # ignore a single top-level label like "control"
        data = next(iter(data.values()))
    return flatten(data)


a, b = load(sys.argv[1]), load(sys.argv[2])
keyword = sys.argv[3] if len(sys.argv) > 3 else ""

print(f"{'metric':<50}{'A':>10}{'B':>10}{'B - A':>10}")
for key in sorted(set(a) | set(b)):
    if keyword in key:
        x, y = a.get(key, 0), b.get(key, 0)
        print(f"{key:<50}{x:>10.2f}{y:>10.2f}{y - x:>10.2f}")