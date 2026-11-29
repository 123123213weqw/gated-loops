import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

m = AutoModelForCausalLM.from_pretrained("/data/wangyue/models/SmolLM-135M",
                                          dtype=torch.float32).cuda().eval()
layers = list(m.model.layers)
print("orig layers:", len(m.model.layers), "config:", m.config.num_hidden_layers)

ids = torch.randint(0, 1000, (1, 16)).cuda()
with torch.no_grad():
    a = m(ids).logits

m.model.layers = nn.ModuleList(layers * 2)
print("after set 2:", len(m.model.layers))
with torch.no_grad():
    b = m(ids).logits

m.model.layers = nn.ModuleList(layers * 4)
print("after set 4:", len(m.model.layers))
with torch.no_grad():
    c = m(ids).logits

print("logit diff 1v2:", (a - b).abs().max().item())
print("logit diff 1v4:", (a - c).abs().max().item())
print("id same module:", layers[0] is m.model.layers[0] is m.model.layers[30])
