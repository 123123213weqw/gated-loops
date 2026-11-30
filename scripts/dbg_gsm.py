import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import gsm8k as G

ck = torch.load("/data/wangyue/runs/gsm8k/dense_s0.pt", map_location="cpu")
m, tok = G.build("/data/wangyue/models/Qwen_Qwen3-1.7B", 0, 0, 1, dtype=torch.bfloat16)
m.load_state_dict(ck["state"], strict=False)
m.cuda().eval()
data = G.load_gsm8k("/data/wangyue/datasets/gsm8k/test.parquet")[:3]
for q, a, gold in data:
    p = G.chat(tok, q, None, True)
    ids = tok(p, return_tensors="pt").input_ids.cuda()
    out = m.generate(ids, max_new_tokens=384, do_sample=False, pad_token_id=tok.pad_token_id)
    txt = tok.decode(out[0, ids.size(1):], skip_special_tokens=True)
    print("=" * 60)
    print("GOLD:", gold, "| extracted:", G.NUM.findall(txt.split("\\boxed")[-1]) or G.NUM.findall(txt))
    print("OUT:", txt[:400].replace("\n", " "))
