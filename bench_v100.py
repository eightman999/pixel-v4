import argparse, time, json, sys
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--sparse", action="store_true")
    ap.add_argument("--d-trunk", type=int, default=1024)
    ap.add_argument("--n-trunk", type=int, default=9)
    ap.add_argument("--seq", type=int, default=1020)
    ap.add_argument("--device-match", type=str, default="V100")
    args = ap.parse_args()

    assert torch.cuda.is_available()
    dev = None
    for i in range(torch.cuda.device_count()):
        if args.device_match in torch.cuda.get_device_name(i):
            dev = i
    assert dev is not None, "device not found"
    torch.cuda.set_device(dev)
    print("device:", torch.cuda.get_device_name(dev), flush=True)

    from fhp.configuration_foveated_hyperpixel import FoveatedHyperPixelConfig
    from fhp.modeling_foveated_hyperpixel import FoveatedHyperPixelForCausalLM

    cfg = FoveatedHyperPixelConfig(
        d_trunk=args.d_trunk,
        n_trunk_layers=args.n_trunk,
        force_full_trunk=not args.sparse,
    )
    model = FoveatedHyperPixelForCausalLM(cfg).cuda()
    nparams = sum(p.numel() for p in model.parameters())
    print(f"params: {nparams/1e6:.1f}M  sparse={args.sparse}  batch={args.batch} seq={args.seq}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    g = torch.Generator(device="cuda").manual_seed(1234)
    input_ids = torch.randint(0, cfg.vocab_size, (args.batch, args.seq), device="cuda", generator=g)
    labels = input_ids.clone()

    model.train()
    def step(with_opt):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model(input_ids=input_ids, labels=labels)
        scaler.scale(out.loss).backward()
        if with_opt:
            scaler.step(opt)
            scaler.update()
        return float(out.loss.detach())

    losses = []
    for _ in range(args.warmup):
        losses.append(step(True))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # forward+backward only
    t0 = time.perf_counter()
    for _ in range(args.steps):
        losses.append(step(False))
    torch.cuda.synchronize()
    fb_time = time.perf_counter() - t0
    fb_toks = args.batch * args.seq * args.steps / fb_time

    # full step incl optimizer
    t0 = time.perf_counter()
    for _ in range(args.steps):
        losses.append(step(True))
    torch.cuda.synchronize()
    full_time = time.perf_counter() - t0
    full_toks = args.batch * args.seq * args.steps / full_time

    print(json.dumps({
        "params_M": round(nparams/1e6, 1),
        "sparse": args.sparse,
        "batch": args.batch,
        "seq": args.seq,
        "fb_tok_s": round(fb_toks),
        "full_step_tok_s": round(full_toks),
        "peak_mem_GiB": round(torch.cuda.max_memory_allocated()/2**30, 2),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_finite": all(l == l and abs(l) != float("inf") for l in losses),
    }), flush=True)

if __name__ == "__main__":
    main()
