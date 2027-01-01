# gfx1250 Kimi-K3.1 tree, 2027-01-01

This branch = the five gfx1250 branches (`gfx1250-a16w16-ring-splitk`, `omuhamma-moe`, `gfx1250-flash-kda-prefill-k31`,
`gfx1250-lamport-ar-attn-res`, `gfx1250-attn-res`) + FlyDSL versions of the HIP kernels + new decode kernels.
It belongs to ROCm/vllm, branch `omuhamma/k31-1250`. Use both together. For review use the single branches.

## Set up (inside the omk31-v37 container)

```
git clone --filter=blob:none -b omuhamma/gfx1250-e2e-1223 https://github.com/ROCm/aiter.git aiter_src
git clone --filter=blob:none -b omuhamma/k31-1250 https://github.com/ROCm/vllm.git vllm_src
bash aiter_src/experimental/e2e_0101/setup.sh vllm_src ~/e2e_0101
```

Kernel tests need only the printed PYTHONPATH.

## New decode kernels, all off by default

Set the same values on every rank.

| Switch | Effect | Tested |
|---|---|---|
| `VLLM_K31_QUERY_GATHER=1`, `VLLM_K31_KEYS_IN_GATHER=1` | DSA: query pack, query gather, score gather and key insert in one launch | four GPUs, same bits |
| `VLLM_K31_TAIL_NORM=2` | MoE: expert sum, all-reduce and RMS norm in one launch | four GPUs, same bits |
| `VLLM_K31_ROUTER_TAGS=1` | router and sort hand over counts with a tag | one GPU, same bits |
| `VLLM_K31_EXPERT_STAGES=1` | expert GEMMs: longer K stages and the read-once hint | **not ready**: one GPU, same bits, but the `v_nop` behind each tensor load is missing |
| `VLLM_K31_MOE_WIDE=flat` | MoE MonoKernel for 17 to 48 rows | one GPU with simulated peers, same bits |

No server has run with these switches yet.
