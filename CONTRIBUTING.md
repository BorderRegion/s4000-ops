# Contributing to s4000-ops

Thank you for your interest in improving `s4000-ops` for MTT S4000 (`mp_22`).

## Development Setup

```bash
git clone https://github.com/BorderRegion/s4000-ops.git
cd s4000-ops
pip install --no-build-isolation --no-deps -e .
```

To keep build caches out of system temporary directories and bound compile memory:

```bash
export MAX_JOBS=4
export S4000_OPS_CACHE_DIR=/path/to/cache/torch_ext
export TRITON_CACHE_DIR=/path/to/cache/triton
```

## Verification Requirements

Every operator change or new kernel must:

1. **Pass strict CPU FP32/FP64 reference tests** (including backward gradchecks for trainable ops and non-power-of-two/tail shapes):
   ```bash
   pytest -v tests/test_all_ops.py
   ```
2. **Verify no performance regressions** on MTT S4000 (`mp_22`):
   ```bash
   python benchmarks/bench_ops.py
   python benchmarks/bench_e2e.py
   ```
3. **Respect `mp_22` hardware specifics**:
   - Wavefront size is `128`, with `__shfl_down_sync` operating on 32-lane sub-warps.
   - Pass `en_wmma=True` on Triton `tl.dot` kernels where TensorCore throughput is needed.
   - Never rely on `fp8.to(bf16/fp16)` on `mp_22` (use bitwise uint8 decode).

## Regenerating the Benchmark Figure

After updating verified numbers in `benchmarks/plot_benchmarks.py`:

```bash
python benchmarks/plot_benchmarks.py
```

## Licensing

Contributions are licensed under the project's [MITNC-1.1](LICENSE) license.
