import sys, torch
sys.path.insert(0, "/workspace/moe_work/opt_1215/topk")
import proto_prefill_v3 as P
M, ctx = int(sys.argv[1]), int(sys.argv[2])
g = torch.Generator(device="cuda").manual_seed(42)
lg = torch.randn((M, ((ctx+255)//256)*256), device="cuda", generator=g)[:, :ctx]
ks = torch.zeros(M, dtype=torch.int32, device="cuda")
ke = torch.arange(ctx - M + 1, ctx + 1, dtype=torch.int32, device="cuda").clamp(min=1)
out = torch.empty((M, 2048), dtype=torch.int32, device="cuda")
P.run_v3(lg, ks, ke, out, vpt=16, warp_junk=True, wpe=8)
torch.cuda.synchronize()
e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
e0.record(); P.run_v3(lg, ks, ke, out, vpt=16, warp_junk=True, wpe=8); e1.record()
torch.cuda.synchronize()
print(f"v3 {M}x{ctx}: {e0.elapsed_time(e1)*1e3:.2f} us")
