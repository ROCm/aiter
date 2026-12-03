"""Repro: CK batch prefill is intermittently wrong at page_size=16 + causal (soft cap 0).

Same inputs are fine at page_size=1 and with soft cap 30; repeated calls on one
input give different outputs. FlyDSL is checked against the same reference.
"""

import torch

from bench_batch_prefill import err_stats, make_case, ref_attention, run_ck, run_fly


def check(tag, qo, kv, pad=0, hq=8, hk=2, d=128, page=16, seed=0, **kw):
    c = make_case(len(qo), qo, kv, hq, hk, d, page, torch.bfloat16, seed=seed, **kw)
    if pad:
        c["kv_indices"] = torch.nn.functional.pad(c["kv_indices"], (0, pad))
    scale = d**-0.5
    ref = ref_attention(c, True, scale)
    ck = run_ck(c, True, scale)
    fly = run_fly(c, True, scale)
    print(f"{tag:<34} ck(max,bad%)={err_stats(ck, ref, torch.bfloat16)[::2]} "
          f"fly={err_stats(fly, ref, torch.bfloat16)[::2]}")
    for b in range(len(qo)):
        s = slice(c["cu_q_cpu"][b], c["cu_q_cpu"][b + 1])
        diff = (ck[s].float() - ref[s]).abs().amax(dim=(1, 2))
        bad_rows = (diff > 0.05).nonzero().flatten()
        if len(bad_rows):
            print(f"    batch {b}: qo={qo[b]} kv={kv[b]} bad rows {bad_rows.min().item()}..{bad_rows.max().item()}"
                  f" ({len(bad_rows)} rows)")


if __name__ == "__main__":
    check("suite-like varlen", [51, 432, 200], [77, 764, 300])
    check("varlen + pad 128", [51, 432, 200], [77, 764, 300], pad=128)
    check("uniform q=k=512", [512] * 3, [512] * 3)
    check("uniform q=256 k=512", [256] * 3, [512] * 3)
    check("uniform q=k=500 (partial page)", [500] * 3, [500] * 3)
    check("b=1 q=51 k=77", [51], [77])
    check("b=1 q=432 k=764", [432], [764])
    check("page 1 same lens", [51, 432, 200], [77, 764, 300], page=1)
