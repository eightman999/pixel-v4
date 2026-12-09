import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn

WORK = os.environ.get("PIXEL_WORK", os.path.expanduser("~/pixel-bench"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=1020)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--out", type=str, default="v4_smoke.pt")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--ckpt-every", type=int, default=0)
    ap.add_argument("--logname", type=str, default="train_log.jsonl")
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--data-dir", type=str, default="")
    ap.add_argument("--table", type=str, default="token_byte_table.npy")
    ap.add_argument("--tokenizer", type=str, default="tokenizer.json")
    ap.add_argument("--val-name", type=str, default="val.bin")
    ap.add_argument("--init-from", type=str, default="")
    args = ap.parse_args()

    dev = None
    for i in range(torch.cuda.device_count()):
        if "V100" in torch.cuda.get_device_name(i):
            dev = i
    torch.cuda.set_device(dev)
    print("device:", torch.cuda.get_device_name(dev), flush=True)

    from fhp.configuration_foveated_hyperpixel import FoveatedHyperPixelConfig
    from fhp.modeling_foveated_hyperpixel import FoveatedHyperPixelForCausalLM

    cfg = FoveatedHyperPixelConfig(vocab_size=args.vocab, d_trunk=1024, n_trunk_layers=9, force_full_trunk=True)
    model = FoveatedHyperPixelForCausalLM(cfg)

    # fill token_byte_table from tokenizer (the missing piece in the public repo)
    table = np.load(os.path.join(WORK, args.table))
    with torch.no_grad():
        model.embed.token_byte_table.copy_(torch.from_numpy(table))
    filled = (model.embed.token_byte_table[:, 0] != 256).float().mean().item()
    print(f"byte table filled rows: {filled:.3f}", flush=True)

    # sane init (their _init_weights is a no-op pass)
    def init_fn(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    for _m in model.modules():
        init_fn(_m)
    model = model.cuda()
    nparams = sum(p.numel() for p in model.parameters())
    print(f"params: {nparams/1e6:.1f}M", flush=True)

    ddir = os.path.join(WORK, args.data_dir) if args.data_dir else WORK
    train = np.memmap(os.path.join(ddir, "train.bin"), dtype=np.uint16, mode="r")
    val = np.memmap(os.path.join(ddir, args.val_name), dtype=np.uint16, mode="r")
    stats = {"val_bytes_per_token": 5.477}
    if args.data_dir:
        st = json.load(open(os.path.join(ddir, "stats.json")))
        vn = args.val_name.replace("val_", "").replace(".bin", "")
        stats = {"val_bytes_per_token": st[vn]["val_bytes_per_token"]}
    bpt = stats["val_bytes_per_token"]
    print(f"train tokens: {len(train)/1e6:.1f}M  val tokens: {len(val)/1e6:.2f}M  val bytes/token: {bpt:.3f}", flush=True)

    rng = np.random.default_rng(42)
    def get_batch(data, bs):
        ix = rng.integers(0, len(data) - args.seq - 1, size=bs)
        x = np.stack([np.asarray(data[i:i + args.seq], dtype=np.int64) for i in ix])
        return torch.from_numpy(x).cuda()

    val_rng = np.random.default_rng(123)
    val_ix = val_rng.integers(0, len(val) - args.seq - 1, size=40)

    @torch.no_grad()
    def eval_bpb():
        model.eval()
        tot, cnt = 0.0, 0
        for j in range(0, 40, 8):
            chunk = val_ix[j:j + 8]
            x = np.stack([np.asarray(val[i:i + args.seq], dtype=np.int64) for i in chunk])
            xt = torch.from_numpy(x).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model(input_ids=xt, labels=xt)
            tot += float(out.loss) * len(chunk)
            cnt += len(chunk)
        model.train()
        ce = tot / cnt
        return ce, ce / math.log(2) / bpt

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        p = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * 0.1 + 0.5 * args.lr * 0.9 * (1 + math.cos(math.pi * p))

    logf = open(os.path.join(WORK, args.logname), "a")
    model.train()
    t_start = time.time()
    tok_seen = 0
    for step in range(args.steps):
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step)
        x = get_batch(train, args.batch)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model(input_ids=x, labels=x)
        scaler.scale(out.loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        tok_seen += args.batch * args.seq
        if step % 25 == 0 or step == args.steps - 1:
            el = time.time() - t_start
            rec = {"step": step, "loss": round(float(out.loss), 4), "elapsed_s": round(el), "tok_s": round(tok_seen / max(1, el))}
            print(json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n"); logf.flush()
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            ce, bpb = eval_bpb()
            rec = {"step": step + 1, "val_ce": round(ce, 4), "val_bpb": round(bpb, 4)}
            print(json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n"); logf.flush()
        if args.ckpt_every and (step + 1) % args.ckpt_every == 0 and step + 1 < args.steps:
            ck = os.path.join(WORK, args.out.replace(".pt", f"_step{step + 1}.pt"))
            torch.save(model.state_dict(), ck)
            print("ckpt saved", ck, flush=True)

    torch.save(model.state_dict(), os.path.join(WORK, args.out))
    print("saved", args.out, flush=True)

    # sample generation (manual loop, no cache)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(WORK, args.tokenizer))
    prompt = "むかしむかし、あるところに"
    ids = tok.encode(prompt).ids
    model.eval()
    cur = torch.tensor([ids], dtype=torch.long).cuda()
    gen = []
    with torch.no_grad():
        for _ in range(120):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(input_ids=cur).logits
            nxt = int(torch.argmax(logits[0, -1]).item())
            gen.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long).cuda()], dim=1)
            if cur.shape[1] >= 1000:
                cur = cur[:, -500:]
    print("PROMPT:", prompt, flush=True)
    print("GEN:", tok.decode(gen), flush=True)

if __name__ == "__main__":
    main()
