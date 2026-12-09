import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.environ.get("PIXEL_WORK", os.path.expanduser("~/pixel-bench")))
from fhp.modeling_foveated_hyperpixel import FoveatedHyperPixelForCausalLM, FoveatedHyperPixelConfig
from tokenizers import Tokenizer

WORK = os.environ.get("PIXEL_WORK", os.path.expanduser("~/pixel-bench"))
DEV = "cuda:0"
SEQ, BS = 1020, 32

def main():
    weights = sys.argv[1] if len(sys.argv) > 1 else "v4_4h.pt"
    cfg = FoveatedHyperPixelConfig(vocab_size=32768, d_trunk=1024, n_trunk_layers=9, force_full_trunk=True)
    model = FoveatedHyperPixelForCausalLM(cfg)
    table = np.load(os.path.join(WORK, "jtok_v4", "token_byte_table.npy"))
    with torch.no_grad():
        buf = model.embed.token_byte_table
        buf.copy_(torch.from_numpy(table).to(buf.dtype))
    sd = torch.load(os.path.join(WORK, weights), map_location="cpu")
    model.load_state_dict(sd)
    model = model.to(DEV).eval()

    stats = json.load(open(os.path.join(WORK, "data_v4", "stats.json")))
    out = {}
    for domain in ["novel", "knowledge", "dialogue"]:
        val = np.memmap(os.path.join(WORK, "data_v4", f"val_{domain}.bin"), dtype=np.uint16, mode="r")
        n = (len(val) - 1) // SEQ
        tot_loss, tot_tok = 0.0, 0
        with torch.no_grad():
            for i in range(0, n, BS):
                chunk = np.stack([np.array(val[j * SEQ:(j + 1) * SEQ + 1]) for j in range(i, min(i + BS, n))])
                x = torch.from_numpy(chunk).long().to(DEV)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(input_ids=x[:, :-1]).logits
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum")
                tot_loss += loss.item()
                tot_tok += x[:, 1:].numel()
        ce = tot_loss / tot_tok
        bpb = ce / np.log(2) * (1 / stats[domain]["val_bytes_per_token"])
        out[domain] = {"ce": round(ce, 4), "bpb": round(float(bpb), 4)}
        print(domain, out[domain], flush=True)

    tok = Tokenizer.from_file(os.path.join(WORK, "jtok_v4", "tokenizer.json"))
    prompts = [
        "雨の降る駅で、彼女は傘もささずに立っていた。",
        "「明日の会議、資料はできてる？」\n「ああ、昨夜なんとか仕上げたよ」\n「助かる。じゃあ先に目を通してもらえる？」",
    ]
    for p in prompts:
        ids = tok.encode(p).ids
        x = torch.tensor([ids], dtype=torch.long, device=DEV)
        with torch.no_grad():
            for _ in range(120):
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(input_ids=x).logits
                probs = torch.softmax(logits[0, -1].float() / 0.8, dim=-1)
                nxt = torch.multinomial(probs, 1)
                x = torch.cat([x, nxt.view(1, 1)], dim=1)
        print("PROMPT:", p)
        print("GEN:", tok.decode(x[0].tolist()))
        print("---")
    json.dump(out, open(os.path.join(WORK, "eval_4h_domains.json"), "w"))

if __name__ == "__main__":
    main()
