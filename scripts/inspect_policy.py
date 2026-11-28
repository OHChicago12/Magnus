import sys, os
from ray.rllib.core.rl_module.rl_module import RLModule

ckpt = sys.argv[1]
path = os.path.abspath(os.path.join(ckpt, "learner_group/learner/rl_module/default_policy"))
module = RLModule.from_checkpoint(path)

total = 0
for name, p in module.named_parameters():
    print(f"{name:60s} {tuple(p.shape)}")
    total += p.numel()
print(f"total parameters: {total} (about {total * 4 / 1024:.0f} KB as float32)")