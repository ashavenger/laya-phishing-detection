import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoConfig, AutoModel
from test_synthetic_eval import DecisionModel, predict_symmetrized

device = torch.device('cpu')
hf = Path.home() / '.cache/huggingface/hub/models--convaiinnovations--laya/snapshots'
base_dir = list(hf.glob('*'))[0]
tok = AutoTokenizer.from_pretrained(str(base_dir / 'tokenizer'))
ecfg = AutoConfig.from_pretrained(str(base_dir / 'encoder'))
model = DecisionModel(AutoModel.from_config(ecfg)).to(device)
ckpt = torch.load('laya_v2_output/best_laya_model.pt', map_location='cpu')
model.load_state_dict(ckpt['model_state_dict'], strict=False)
model.eval()
temp = float(ckpt.get('temperature', 3.2081))

pairs = [
    ("https://google.com/", "https://accounts.google.com/ServiceLogin"),
    ("https://python.org/", "https://docs.python.org/3/library/urllib.parse.html"),
    ("https://microsoft.com/", "https://azure.microsoft.com/en-us/pricing/"),
    ("https://paypal.com/", "https://www.paypal.com/us/home"),
    ("https://ebay.com/", "https://www.ebay.com/itm/285492819283")
]

print("=" * 95)
print(f"{'DOMAIN ROOT (BARE)':<30} | {'ROOT PRED':<15} | {'DEEP PATH / SUBDOMAIN':<40} | {'PATH PRED'}")
print("=" * 95)

for root_u, path_u in pairs:
    r_lab, _, r_conf, r_p, _ = predict_symmetrized(model, tok, root_u, temp, device)
    p_lab, _, p_conf, p_p, _ = predict_symmetrized(model, tok, path_u, temp, device)
    print(f"{root_u:<30} | {r_lab:<8} ({r_conf:>5.1f}%) | {path_u:<40} | {p_lab:<8} ({p_conf:>5.1f}%)")
print("=" * 95)
