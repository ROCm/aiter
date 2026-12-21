# Contributing to AITER

Thank you for your interest in contributing to AITER! We are building a high-performance inference runtime optimized for AMD GPUs with ROCm. Our community welcomes contributions of all kinds, whether you're fixing bugs, optimizing kernels, adding new operators, or improving documentation.

## Ways to Contribute

There are several ways you can contribute to AITER:

* **Report Issues**: Identify and report bugs, performance issues, or unexpected behavior
* **Add Operators**: Request or implement new operators for LLM inference
* **Optimize Kernels**: Improve existing HIP/CK/Triton kernel performance
* **Hardware Support**: Extend support for new AMD GPU architectures (MI200, MI300, etc.)
* **Documentation**: Improve docs, add tutorials, or write performance guides
* **Code Review**: Review pull requests and provide constructive feedback (see [REVIEWERS.md](REVIEWERS.md)
  for how to become a reviewer)
* **Community Support**: Answer questions and help other users

We also encourage you to share your experiences with AITER in blog posts, social media, or conference talks. If AITER helps your project, please consider starring our repository!

---

## Getting Started

### Job Board

Not sure where to start? Check out these tasks:

* **Good First Issues**: Simple bugs or small enhancements
* **Help Wanted**: Features or optimizations that need community help
* **Kernel Optimization**: Performance improvement opportunities for existing operators
* **New Operator Requests**: Missing operators needed for new models

### Prerequisites

Before contributing, ensure you have:

* **AMD GPU**: MI200, MI300 series, or compatible ROCm hardware
* **ROCm**: Version 5.7+ installed and configured
* **Python**: 3.9, 3.10, 3.11, or 3.12
* **PyTorch**: ROCm-enabled PyTorch 2.0+
* **Git**: For version control

---

## Development Setup

### 1. Fork and Clone

Fork the AITER repository to your GitHub account, then clone it:

```bash
git clone https://github.com/<<your_username>>/aiter.git
cd aiter
git remote add upstream https://github.com/ROCm/aiter.git  # Add upstream remote
```

### 2. Set Up Python Environment

We recommend using a virtual environment:

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Upgrade pip
pip install --upgrade pip
```

### 3. Install AITER from Source

For Python-only development:

```bash
# Install with precompiled kernels
PREBUILD_KERNELS=1 GPU_ARCHS="gfx942;gfx950" python setup.py develop
```

For full development (Python + HIP/CK kernels):

```bash
# Build all kernels from source
pip install -e .
```
```

---

## Code Quality

### Pre-commit Hooks

AITER uses `pre-commit` to maintain code quality. Install it before making changes:

```bash
pip install black==26.10.1 ruff==0.16.0
apt install clang-format-18

# Install pre-commit hooks
bash ./.githooks/install
```

This will automatically:
* Format Python code with `black`
* Lint Python code with `ruff`
* Format C++/HIP code with `clang-format`
* Check for common issues

### Manual Linting

To manually run linters:

```bash
# Python formatting
black aiter/ op_tests/

# Python linting
ruff check aiter/ op_tests/

# C++/HIP formatting
find csrc/ -name "*.cu" -o -name "*.h" -o -name "*.cpp" | xargs clang-format-18 -i
```

### Code Style Guidelines

**Python Code:**
* Follow [PEP 8](https://pep8.org/)
* Use type hints for function signatures
* Maximum line length: 88 characters (black default)
* Use descriptive variable names

**C++/HIP Code:**
* Follow [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html)
* Use `snake_case` for functions and variables
* Use `PascalCase` for classes
* Comment complex kernel logic and optimizations
* Always document performance-critical sections

**Kernel Development:**
* Optimize for memory bandwidth (most operators are memory-bound)
* Use vectorized loads/stores when possible (vec4, vec8, vec16)
* Minimize global memory accesses
* Document arithmetic intensity and roofline analysis
* Include performance benchmarks in PR description
* **Minimize external dependencies** - avoid adding new third-party libraries

---

## Testing

### Running Tests

The standard runner executes operator tests in `op_tests/` as scripts or under pytest.

```bash
# Run a standard test with the PR iteration setting
AITER_TEST_ITERS=1 AITER_TEST=op_tests/test_rmsnorm2d.py bash .github/scripts/aiter_test.sh

# Run a pytest module
python -m pytest op_tests/test_batched_gemm_zero_m.py

# Run a specific test file directly
python op_tests/test_rmsnorm2d.py

# Run with specific parameters
python op_tests/test_rmsnorm2d.py --dtype bf16 --m 1024 --n 4096

# Run Triton-specific tests
python op_tests/triton_tests/normalization/test_rmsnorm.py

# Run multi-GPU tests
MULTIGPU=TRUE bash .github/scripts/aiter_test.sh
```

Standard PR runs set `AITER_TEST_ITERS=1`. Shared timing helpers call the
operator once and return `NaN` for latency. Leave the variable unset to collect
timings. Add `AITER_TEST_LOG_KERNELS=1` to a separate correctness run to record
the GPU kernel names launched inside those helpers.

### Adding Tests

Put representative correctness cases for every dispatch path and important
boundary, fallback, and regression cases in the PR suite. Use
`aiter.test_common.full_test_matrix()` to extend that suite with supplementary
shapes, seeds, and other sweeps when `AITER_FULL_MATRIX=1`. When moving coverage,
record the PR cases that remain and verify that the nightly job runs the moved
cases. Reuse reference functions in `op_tests/_ref/`.

A standalone operator test can use the following pattern.

```python
# op_tests/test_new_operator.py
import torch
import argparse
from aiter.ops import new_operator
from aiter.test_common import assertAllclose, perftest
from aiter import dtypes

@perftest()
def run_reference(input, param):
    """Reference implementation."""
    # Your reference implementation
    return expected_output

@perftest()
def run_aiter(input, param):
    """AITER optimized implementation."""
    return new_operator(input, param)

def test_new_operator(dtype, m, n, param=None):
    """Test operator correctness and performance."""
    input_tensor = torch.randn(m, n, dtype=dtype, device='cuda')
    
    # Run both implementations
    expected, _ = run_reference(input_tensor, param)
    output, _ = run_aiter(input_tensor, param)
    
    # Check correctness
    assertAllclose(output, expected, rtol=1e-3, atol=1e-3)
    print(f"✓ Test passed for dtype={dtype}, m={m}, n={n}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dtype", type=str, default=None,
                       help="Data type (e.g., bf16, fp16)")
    parser.add_argument("-m", type=int, default=None, help="M dimension")
    parser.add_argument("-n", type=int, default=None, help="N dimension")
    
    args = parser.parse_args()
    
    # Define test configurations
    l_dtype = [torch.float16, torch.bfloat16]
    l_m = [1024, 2048, 4096]
    l_n = [4096, 8192]
    
    if args.dtype:
        l_dtype = [dtypes.d_dtypes[args.dtype]]
    if args.m:
        l_m = [args.m]
    if args.n:
        l_n = [args.n]
    
    # Run tests
    for dtype in l_dtype:
        for m in l_m:
            for n in l_n:
                test_new_operator(dtype, m, n)
```

**Key Features:**
- Use `@perftest()` decorator for performance timing
- Use `assertAllclose()` or assert on the mismatch ratio returned by `checkAllclose()`
- Support command-line arguments for flexible testing
- Print clear pass/fail messages

### Testing on Different Hardware

If you don't have access to specific AMD GPU models, mention this in your PR. Our CI system will run tests on:
* MI300X (gfx942)
* MI350X (gfx950)

---

## Kernel Development

### General Principles

When developing new operators:

* **Minimize External Dependencies**: Avoid introducing new third-party libraries whenever possible
  - Prefer using existing dependencies: PyTorch, ROCm/HIP, Composable Kernel (CK), Triton
  - If a new dependency is absolutely necessary, discuss it in the PR and provide strong justification
  - Consider implementing functionality from scratch if the dependency is small or simple
  - Avoid dependencies that are not well-maintained or AMD GPU-specific

### HIP Kernel Development

When developing or modifying HIP kernels:

1. **Use JIT Compilation System**:
   ```python
   from aiter.jit import compile_ops
   
   @compile_ops(
       srcs=["path/to/kernel.cu"],
       extra_hip_flags=["-O3", "-DCK_TILE_FMHA_FWD_FAST_EXP2=1"]
   )
   def my_operator(input: torch.Tensor) -> torch.Tensor:
       return torch_ops.my_operator_kernel(input)
   ```

2. **Profile Memory Access Patterns**:
   ```bash
   # Use AITER_LOG_MORE=1 to analyze kernel performance
   AITER_LOG_MORE=1 python3 op_tests/test_gemm_a8w8.py
   ```

3. **Check Roofline Model**:
   - Document arithmetic intensity (FLOPs/Byte)
   - Compare against hardware peak (MI300X: ~380 TFLOPS FP16, 3.2 TB/s)
   - Explain if kernel is compute-bound or memory-bound

4. **Optimize for Coalesced Access**:
   ```cpp
   // Good: Coalesced access
   vec8_t<scalar_t> data = vectorized_ptr[blockIdx.x * vec_size + threadIdx.x];
   
   // Bad: Strided access
   scalar_t data = ptr[threadIdx.x * stride];  // Avoid when stride is large
   ```

### Composable Kernel (CK) Integration

When integrating CK tiles:

1. **Generate CK Instances**:
   ```bash
   cd 3rdparty/composable_kernel/example/ck_tile/01_fmha
   python generate.py -d fwd --receipt 200 --filter "*bf16*" --output_dir /tmp/ck_gen
   ```

2. **Add to JIT Pipeline**:
   ```python
   blob_gen_cmd = [
       f"{CK_DIR}/example/ck_tile/01_fmha/generate.py -d fwd --filter {filter_pattern} --output_dir {{}}"
   ]
   ```

3. **Register with PyTorch**:
   ```cpp
   TORCH_LIBRARY(aiter, m) {
       m.def("my_ck_op(Tensor input) -> Tensor");
   }
   ```

### Triton Kernel Development

Triton and Gluon kernels follow the rules in
[aiter/ops/triton/README.md](aiter/ops/triton/README.md#rules). The most
important rules:

1. Before you add a kernel, find kernels with the same or almost the same
   function. Do not add a duplicate.
2. Each kernel has a public wrapper, a unit test and a benchmark.
3. Each launchable kernel has `repr=make_kernel_repr(...)`.
4. Each kernel is in the correct folder, and its tuning values are in JSON
   files in `aiter/ops/triton/configs/`, not in Python.
5. Common code, such as activations, shuffles and config loading, comes from
   the shared modules. Do not write local copies.
6. Comments are short: one or two sentences.
7. Docs, comments and PR descriptions use
   [ASD-STE100](https://www.asd-ste100.org/) (Simplified Technical English).

---

## Performance Testing

### Benchmarking Operators

Always benchmark your changes:

```bash
# Benchmark single operator
python op_tests/op_benchmarks/triton/bench_rmsnorm.py

```

### Performance Requirements

For kernel PRs, include in description:
* **Hardware**: GPU model (e.g., MI300X)
* **Baseline**: Performance before changes
* **Optimized**: Performance after changes
* **Improvement**: Percentage gain
* **Bandwidth Utilization**: % of peak memory bandwidth
* **Roofline Analysis**: Where operator sits on roofline model

Example:
```
## Performance Results (MI300X)

| Config | Baseline | Optimized | Improvement |
|--------|----------|-----------|-------------|
| FP16, BS=1024, HS=4096 | 180 μs | 150 μs | 16.7% |
| BF16, BS=2048, HS=8192 | 720 μs | 600 μs | 16.7% |

Bandwidth Utilization: 78% of peak (2.5 TB/s / 3.2 TB/s)
Arithmetic Intensity: 0.83 FLOPs/Byte (memory-bound as expected)
```

---

## Documentation

### Building Documentation

AITER uses deepwiki for documentation:

https://deepwiki.com/ROCm/aiter

## Pull Requests

### Before Submitting

Ensure your PR:
* [ ] Passes all pre-commit hooks
* [ ] Includes relevant tests
* [ ] Updates documentation if needed
* [ ] Includes performance benchmarks (for kernel changes)
* [ ] Has a clear, descriptive title
* [ ] Changes one kernel backend (see below)

### One Backend Per PR

A PR changes kernels of one backend only: Triton/Gluon, HIP, ASM, CK, OPUS or
FlyDSL. Triton and Gluon count as one backend. Each backend has its own owners,
tests and CI jobs, and a PR that mixes two waits on both. If the title
automation puts two backend tags on your PR, split it.

Work that spans backends becomes one PR per backend. When one part cannot
merge without the other -- a kernel in one backend and the dispatch change in
another, say -- open them as
[stacked pull requests](https://docs.github.com/en/pull-requests/get-started/about-stacked-prs):
the second PR's branch starts from the first one's and targets it instead of
`main`, so each is reviewed on its own and they merge in order. `gh stack`
does the bookkeeping; from a fork, set the base branch by hand.

### PR Title Format

PR titles carry two kinds of bracket tags.

**Component tags — applied automatically.** A GitHub Action
(`.github/workflows/pr-title-tags.yaml`) derives these from the files the PR
changes and keeps them in sync on every push, so you don't need to add them
yourself. The same components are also applied as PR labels (the title shows
at most three; the labels carry the full set). Kernel-backend tags come first,
ordered by how many lines the PR changes in each, so the first tag is the
backend the PR is mostly about. Hand-written variants
(`[TRITON]`, `[Gluon]`, `[CK_TILE]`, `[Doc]`, ...) are normalized to the
canonical forms:

* `[Triton/Gluon]` - Triton/Gluon kernels (`aiter/ops/triton/`, `aiter/aot/triton/`, triton tests and benchmarks)
* `[ASM]` - assembly kernels (`hsa/`, `*_asm.py`)
* `[HIP]` - HIP/C++ sources (`csrc/`, HIP benchmarks)
* `[CK]` - Composable Kernel (`csrc/ck_*`, `csrc/include/ck_tile/`, the `composable_kernel` submodule)
* `[OPUS]` - OPUS kernels (`aiter/ops/opus/`, `csrc/opus_*`, `csrc/include/opus/`, OPUS tests)
* `[FlyDSL]` - FlyDSL kernels (`aiter/ops/flydsl/`, `aiter/aot/flydsl/`, FlyDSL tests)
* `[CI]` - `.github/` workflows and scripts
* `[JIT]` - JIT compilation system (`aiter/jit/`)
* `[Build]` - `setup.py`, `pyproject.toml`, requirements, `MANIFEST.in`
* `[Config]` - tuned-config-only changes
* `[Docs]` - documentation-only changes

Add the `no-auto-title` label to opt a PR out of automatic title tagging.

**Type prefixes — added by you.** These are never touched by the automation;
add whichever applies:

* `[Bugfix]` - Bug fixes
* `[Feature]` - New features or operators
* `[Kernel]` - Kernel optimizations or new kernels
* `[Perf]` - Performance optimizations
* `[Test]` - Test additions or fixes
* `[Hardware]` - Hardware-specific changes (e.g., `[Hardware][MI300X]`)
* `[Misc]` - Miscellaneous changes

Examples:
* `[Triton/Gluon] [Perf] Optimize RMSNorm for MI300X using vec16 loads`
* `[CK] [Feature] Add PagedAttention operator with CK backend`
* `[HIP] [Bugfix] Fix numerical instability in FP16 softmax`

### PR Description Template

GitHub automatically loads `.github/pull_request_template.md`. Complete its
summary, motivation, changes, testing and PR Self-Review sections. Complete the
performance, documentation, dependency and breaking-change sections when they
apply, and state why when an expected item was not run or is not applicable.

### Code Review Process

Before requesting a human review, complete the **PR Self-Review** section in the
pull request description for the current head revision. The automated comment
asks one question selected from the files changed by the pull request. It also
reports current Copilot findings, obvious code/test hygiene issues and the
required baseline CI state.

A pull request is ready for human review only when:

* The pull request is no longer a draft.
* The behavior, reason for the change and current revision are stated.
* Validation evidence and anything still unverified are stated.
* Kernel or performance changes include hardware, workload and before/after results.
* The PR-specific question is answered.
* Every changed `op_tests/` file has a stated, non-redundant purpose.
* Current Copilot findings have a substantive author reply. Resolving the
  conversation is recommended but does not block readiness.
* Black, Ruff, repository dependency and Aiter Test Gate checks pass.

Any new push invalidates the previous self-review until the author updates the
reviewed revision and answers for the new head.

1. **Self-review**: Complete PR Self-Review and required baseline CI
2. **Initial Review**: A maintainer reviews a prepared pull request
3. **Feedback**: Address comments and update the self-review after new pushes
4. **Approval**: Obtain the required approval for the latest revision
5. **Merge**: Once all required checks pass, a maintainer will merge

#### Merge requirements

`main` only accepts squash merges. Before a pull request can merge:

* It has at least one approving review, including one from the AITER team.
* The latest push is approved. A new push dismisses earlier approvals, and the last push must be approved
  by someone other than its author, so batch your fixes instead of pushing one at a time.
* Every review conversation is resolved.
* Black, Ruff, repository dependency and Aiter Test Gate checks pass.

The pull request title becomes the commit message, so keep it accurate when the scope changes.

#### Review timeline

A reviewer is usually assigned within one working day after the pull request is ready for human review.
Most pull requests get a first review within a few working days. The exact time depends on the size and
risk of the change and on current project priorities; fixes for regressions and release blockers come first.

If nobody has responded for about a week, mention the contact for the area listed in
[CONTACTS.md](CONTACTS.md), then the backup contact.

On your side, keep CI green and reply to review comments. Pull requests with no activity for an extended
period (around six weeks) may be closed; you are welcome to reopen them.

#### Pull requests from forks

GitHub requires a maintainer to approve workflow runs for first-time contributors, and some GPU jobs need
repository resources that forks do not have. If your CI has not started, or a GPU job needs to be run,
mention the area contact and a maintainer can help run it.

#### Large changes

For a new feature, a new public API or a change that spans several backends, open an issue first to agree on
the approach before writing the code.

---

## Specific Contribution Areas

### Adding New Models

When adding support for a new model:

1. Identify required operators
2. Check if operators exist in AITER
3. Implement missing operators
4. Add model configuration
5. Add accuracy tests
6. Benchmark performance

### Optimizing Existing Kernels

For kernel optimizations:

1. Profile baseline performance with `rocprof`
2. Identify bottleneck (memory-bound vs compute-bound)
3. Apply optimizations:
   - Increase vectorization width
   - Improve memory coalescing
   - Use shared memory effectively
   - Enable software pipelining
4. Verify correctness with tests
5. Document performance improvement

### Hardware-Specific Optimizations

For new AMD GPU architectures:

1. Check architecture features (cache sizes, VGPR count, LDS size)
2. Tune kernel parameters for new hardware
3. Update `get_gfx()` detection
4. Add hardware-specific code paths if needed
5. Update CI to test on new hardware

---

## Community

### Getting Help

* **Issues**: [GitHub Issues](https://github.com/ROCm/aiter/issues)
* **Discussions**: [GitHub Discussions](https://github.com/ROCm/aiter/discussions)

### Code of Conduct

We follow the [Contributor Covenant Code of Conduct](https://www.contributor-covenant.org/). Please be respectful and constructive in all interactions.

---

## Developer Certificate of Origin (DCO)

By contributing to AITER, you certify that your contribution was created in whole or in part by you and that you have the right to submit it under the MIT License, as specified in this project's LICENSE

```bash
git commit -s -m "Your commit message"
```

This adds a `Signed-off-by` line to your commit message.

**Tip**: Enable automatic sign-off in your Git config:
```bash
git config --global format.signoff true
```

---

## Advanced Topics

### JIT Compilation System

AITER uses a custom JIT system for compiling kernels. When modifying:

1. **Adding New Modules**: Update `optCompilerConfig.json`
2. **Dynamic Configuration**: Use `gen_func` in `@compile_ops` decorator
3. **Blob Generation**: Add code generation commands to `blob_gen_cmd`

## FAQ

**Q: My kernel compiles but is slower than expected. What should I check?**

A: 
1. Check memory access patterns (use `rocprof`)
2. Verify coalescing (check `MemUnitBusy`)
3. Measure bandwidth utilization
4. Compare against roofline model

**Q: How do I test on hardware I don't have access to?**

A: Submit your PR and mention hardware limitations. Our CI will test on MI250X and MI300X.

**Q: When should I use HIP vs CK vs Triton?**

A:
* **HIP**: Maximum control, hardware-specific optimizations
* **CK**: High-performance tile-based GEMM-like operations
* **Triton**: Rapid prototyping, easier to write

**Q: My PR conflicts with main branch. How do I resolve?**

A:
```bash
git fetch upstream
git rebase upstream/main
# Resolve conflicts
For more details, refer to the JIT compilation system documentation and comments in the relevant source files.
```

**Q: Can I add a new third-party library dependency?**

A:
We strongly prefer to avoid new dependencies. If you believe a new library is necessary:
1. Check if the functionality can be implemented using existing dependencies (PyTorch, HIP, CK, Triton)
2. Consider implementing the feature from scratch if it's relatively simple
3. If the dependency is essential, provide strong justification in your PR:
   - Why existing solutions don't work
   - Performance benefits or features it provides
   - Library maintenance status and AMD GPU support
   - Impact on build time and binary size

---

## Thank You!

Thank you for contributing to AITER! Your contributions help make AITER the best inference runtime for AMD GPUs. Whether you're optimizing a single kernel or adding a major feature, we appreciate your effort and dedication to the project.

Happy coding! 🚀
