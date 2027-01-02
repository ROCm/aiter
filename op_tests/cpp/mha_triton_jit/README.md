# Triton MHA from a native HIP caller

The source build produces `libaiter_whisper_jit.so` and its C header.
It exposes FP16, contiguous BSHD, unmasked self-attention with head dimension 64.
Q, K, V and output must each be 16-byte aligned. The launcher returns
`hipErrorInvalidValue` for a misaligned buffer before loading a kernel.
The compiler checks the target's Triton MHA forward table for
`fp16_noncausal_head64`, `small_head`, then `default`. The library returns
`hipErrorNotSupported` when the target has no matching config.

From the AITER checkout:

```sh
bash op_tests/cpp/mha_triton_jit/build.sh /path/to/build
bash op_tests/cpp/mha_triton_jit/smoke_test.sh
python -m pytest -q op_tests/triton_tests/attention/test_mha_triton_jit.py
```

Use a HIP development environment with Triton and PyTorch available to the cold-cache compiler. The source build is for Linux.

| Variable | Purpose |
|---|---|
| `AITER_WHISPER_JIT_CACHE` | Private cache directory for the compiled GPU code |
| `AITER_WHISPER_JIT_HELPER` | Path to this directory's `compile.py`, required on cold cache |
| `AITER_WHISPER_PYTHON` | Python with AITER in its import path, defaults to `python3` |

Use a new private cache directory and restart the process when changing the AITER source,
config or Triton version. The library initializes each (device, head count) independently
and remembers missing configs until process exit. Other load errors can be retried.
The v2 disk cache separates architecture, wave size, XCD count and head count.
HIP 7 or newer reports the caller device's XCD count. Builds using older headers use
one XCD. Multi-die scheduling performance has not been measured.

Pass distinct GPU buffers and keep them alive until work on the supplied stream completes.
The smoke test compares nonuniform inputs against FP32 attention on a nonblocking
stream. It runs two direct calls and captures the third for graph replay, then repeats
in a fresh process with the compiler disabled. Each call resets the output to NaNs.
The Triton pytest suite runs the smoke script on HIP GPUs with an MHA table.
