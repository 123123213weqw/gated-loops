import inspect

import torch
from transformers import AutoModelForCausalLM

m = AutoModelForCausalLM.from_pretrained("/data/wangyue/models/SmolLM-135M",
                                          dtype=torch.float32)
inner = m.model
print("type:", type(inner).__name__)
src = inspect.getsource(type(inner).forward)
for i, line in enumerate(src.splitlines()):
    if "layer" in line.lower() or "for " in line:
        print(f"{i:4d}: {line}")
print("---- attrs with layer:")
print([k for k in vars(inner) if "layer" in k.lower()])
print("---- _modules keys:", list(inner._modules.keys()))
