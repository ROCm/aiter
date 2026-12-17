# Static-page batch prefill

`fmha_batch_prefill.csv` describes the page size, layout, dtype, ABI and launch
schedule of each paged ASM kernel. `min_seqlen_q`/`max_seqlen_q` are inclusive;
zero means unbounded. `ts_qo` is the kernel's Q tile size, while
`qtiles_per_workgroup` determines how many such tiles each workgroup processes.
The latter must match the compiled schedule, not simply the attention mask.

Linear K/V calls without a matching manifest row go to FlyDSL if it is
installed, and to CK otherwise or if FlyDSL declines. The kernel's compiled page
size must match the physical cache page size.
