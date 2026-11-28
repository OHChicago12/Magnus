import sys, os
import numpy as np
import torch
from ray.rllib.core.rl_module.rl_module import RLModule

ckpt = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "policy_weights.npz"
path = os.path.abspath(os.path.join(ckpt, "learner_group/learner/rl_module/default_policy"))
module = RLModule.from_checkpoint(path)

w = {n: p.detach().cpu().numpy().astype(np.float32) for n, p in module.named_parameters()}
keys = ["encoder.actor_encoder.net.mlp.0", "encoder.actor_encoder.net.mlp.2", "pi.net.mlp.0"]
W = [w[k + ".weight"] for k in keys]
B = [w[k + ".bias"] for k in keys]


def forward(x, act):
    h = act(W[0] @ x + B[0])
    h = act(W[1] @ h + B[1])
    return (W[2] @ h + B[2])[:4]


acts = {"tanh": np.tanh, "relu": lambda v: np.maximum(v, 0)}
xs = np.random.default_rng(0).normal(size=(20, 104)).astype(np.float32)
with torch.no_grad():
    ref = module.forward_inference({"obs": torch.from_numpy(xs)})["action_dist_inputs"].numpy()[:, :4]
for name, act in acts.items():
    mine = np.stack([forward(x, act) for x in xs])
    print(name, "max difference:", float(np.abs(mine - ref).max()))

np.savez(out, W0=W[0], b0=B[0], W1=W[1], b1=B[1], W2=W[2][:4], b2=B[2][:4])
print("saved", out)