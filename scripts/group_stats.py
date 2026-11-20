import numpy as np

# Recovered episodes (of 450) per training seed: [s1, s2, s3]
data = {
    "clean":    ([382, 350, 392], [334, 381, 323]),
    "latency4": ([379, 370, 352], [349, 390, 318]),
    "latency6": ([379, 366, 337], [361, 390, 323]),
    "latency8": ([380, 354, 315], [369, 395, 328]),
    "noise2.0": ([334, 322, 351], [338, 340, 277]),
    "noise4.0": ([248, 315, 368], [331, 328, 265]),
}

print(f"{'condition':10} {'control':>14} {'memory8':>14} {'diff':>6} {'t':>6}")
for cond, (c, m) in data.items():
    c, m = np.array(c), np.array(m)
    diff = m.mean() - c.mean()
    se = np.sqrt(c.var(ddof=1) / len(c) + m.var(ddof=1) / len(m))
    t = diff / se
    print(f"{cond:10} {c.mean():6.1f} ± {c.std(ddof=1):4.1f} "
          f"{m.mean():6.1f} ± {m.std(ddof=1):4.1f} {diff:6.1f} {t:6.2f}")