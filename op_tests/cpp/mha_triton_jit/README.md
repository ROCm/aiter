# Triton MHA from a native HIP caller

The source build produces `libaiter_whisper_jit.so` and its C header.
It exposes FP16, contiguous BSHD, unmasked self-attention with head dimension 64.
The compiler checks the target's Triton MHA forward table for
`fp16_noncausal_head64`, `small_head`, then `default`. The library returns
`hipErrorNotSupported` when the target has no matching config.

From the AITER checkout:

```sh
bash op_tests/cpp/mha_triton_jit/build.sh /path/to/build
bash op_tests/cpp/mha_triton_jit/smoke_test.sh
```

Use a HIP development environment with Triton and PyTorch available to the cold-cache compiler. The source build is for Linux.

| Variable | Purpose |
|---|---|
| `AITER_WHISPER_JIT_CACHE` | Private cache directory for the compiled GPU code |
| `AITER_WHISPER_JIT_HELPER` | Path to this directory's `compile.py`, required on cold cache |
| `AITER_WHISPER_PYTHON` | Python with AITER in its import path, defaults to `python3` |

Use a new private cache directory when changing the AITER source, config, or Triton version.
The entry point accepts GPU Q/K/V and output buffers, the dimensions, the softmax scale, and the caller's HIP stream.
Keep the buffers alive until work on that stream completes.
The smoke test checks a cold call on a non-default HIP stream, a second call, and a warm-cache call from a new process with the compiler disabled.
