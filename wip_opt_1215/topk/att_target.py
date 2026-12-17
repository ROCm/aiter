"""Single-dispatch target for clean ATT capture on prefill or decode top-k."""
import argparse
import torch

K = 2048

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["prefill", "decode"], required=True)
ap.add_argument("--rows", type=int, required=True)
ap.add_argument("--ctx", type=int, required=True)
ap.add_argument("--values", action="store_true")
ap.add_argument("--ragged", action="store_true")
args = ap.parse_args()

dev = "cuda"
g = torch.Generator(device=dev).manual_seed(42)

if args.kind == "prefill":
    import aiter.ops.triton.topk_prefill as TP
    cols = ((args.ctx + 255) // 256) * 256
    lg = torch.randn((args.rows, cols), device=dev, generator=g)[:, : args.ctx]
    ks = torch.zeros(args.rows, dtype=torch.int32, device=dev)
    ke = torch.arange(args.ctx - args.rows + 1, args.ctx + 1, dtype=torch.int32, device=dev).clamp(min=1)
    out = torch.empty((args.rows, K), dtype=torch.int32, device=dev)
    vals = torch.empty((args.rows, K), dtype=torch.float32, device=dev) if args.values else None
    kw = {"values": vals} if args.values else {}
    # warmup + 1 measured dispatch
    TP.top_k_per_row_prefill(lg, ks, ke, out, K, **kw)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    TP.top_k_per_row_prefill(lg, ks, ke, out, K, **kw)
    e1.record()
    torch.cuda.synchronize()
    print(f"ATT prefill {args.rows}x{args.ctx} vals={args.values}: {e0.elapsed_time(e1)*1e3:.2f} us", flush=True)
else:
    from aiter.ops.triton.topk_decode import top_k_per_row_decode_gluon
    lg = torch.randn((args.rows, args.ctx), device=dev, generator=g)
    if args.ragged:
        sl = torch.randint(max(1, args.ctx // 4), args.ctx + 1, (args.rows,), device=dev, generator=g).int()
        sl[0] = args.ctx
    else:
        sl = torch.full((args.rows,), args.ctx, dtype=torch.int32, device=dev)
    out = torch.empty((args.rows, K), dtype=torch.int32, device=dev)
    vals = torch.empty((args.rows, K), dtype=torch.float32, device=dev) if args.values else None
    top_k_per_row_decode_gluon(lg, 1, sl, out, K, values=vals)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    top_k_per_row_decode_gluon(lg, 1, sl, out, K, values=vals)
    e1.record()
    torch.cuda.synchronize()
    print(f"ATT decode {args.rows}x{args.ctx} rag={args.ragged} vals={args.values}: {e0.elapsed_time(e1)*1e3:.2f} us", flush=True)
