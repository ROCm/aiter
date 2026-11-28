Folded-fp8 GEMM on gfx1201
==========================

``aiter.ops.opus.opus_fp8_fold_a8w8_gfx1201`` is an A8W8 GEMM for fp8 inputs whose per-128K block
scale is already baked into the bytes. The kernel never reads a scale tensor: it is a plain
single-accumulator fp8 GEMM with fp32 accumulation and bf16 output, written for gfx1201 (RDNA4).

The shape sets and every reference number quoted here come from
`ROCm/aiter PR #2350 <https://github.com/ROCm/aiter/pull/2350>`_, which added gfx1201 measurements
for the Qwen3 model shapes to the aiter tuning tables.  **That PR has since been closed**, so it is
cited as a source of measurements rather than as something to merge; its numbers are still what CK's
blockwise GEMM reaches on this chip, and they remain the only gfx1201 block-scale reference in the
tree, so the comparison below is same chip, same shapes, same precision contract.

Usage
-----

.. code-block:: python

   from aiter.ops.opus.opus_fp8_fold_a8w8_gfx1201 import (
       prepare_weight_cfg, prepare_activation, gemm_a8w8_blockscale_prequantized)

   # once, at weight load
   W, cfg = prepare_weight_cfg(wq, ws, small_m_hint=decode_batch)

   # per call
   X = prepare_activation(xq, xs)
   Y = gemm_a8w8_blockscale_prequantized(X, W, cfg_id=cfg)

``prepare_weight_cfg`` returns the weight and its ``cfg_id`` together on purpose. The kernel
cannot tell a row-major weight from a pre-swizzled one, so pairing a weight with the other
layout's ``cfg_id`` reads the wrong bytes without raising anything.

What "folded" means
-------------------

A block-scale GEMM computes

.. math::

   Y = \sum_{kb} \Bigl( \sum_k x_q w_q \Bigr) s_x^{kb} s_w^{kb},
   \qquad x_q = \mathrm{fp8}(x / s_x)

which equals multiplying the dequantised operands in fp32. Folding pushes the scale into the bytes
and rounds once more:

.. math::

   X_f = \mathrm{fp8}(x_q s_x), \qquad W_f = \mathrm{fp8}(w_q s_w), \qquad
   Y = \sum_k X_f W_f

The extra rounding is the only cost. Measured on a 7168x5120 weight, relative RMS:

.. list-table::
   :header-rows: 1
   :widths: 60 20

   * - comparison
     - value
   * - kernel output vs folded-operand fp32 product
     - 1.7e-03
   * - folded vs block-scale product
     - 3.8e-02
   * - kernel output vs fp32 ground truth
     - 5.3e-02

The block-scale product is itself 3.7e-02 from fp32, so the two error sources are independent and
add in quadrature. The tuned tables carry ``errRatio = 3.8e-02``.

Cost of folding
---------------

Fold plus GEMM together, 7168x5120 weight, microseconds:

.. list-table::
   :header-rows: 1
   :widths: 15 35 35

   * - M
     - fold inside the quantiser
     - separate ``prepare_activation``
   * - 16
     - 67
     - 183
   * - 256
     - 186
     - 306
   * - 1024
     - 583
     - 730
   * - 4096
     - 2580
     - 3475

If the quantiser can emit ``fp8(q*s)`` directly it should: that rides along on a pass over data it
already touches, while ``prepare_activation`` reads the quantised fp8 back, upcasts, multiplies and
writes it again.

Weight layout
-------------

.. list-table::
   :header-rows: 1
   :widths: 20 10 55

   * - layout
     - cfg_id
     - when
   * - row-major
     - -1
     - ``M >= 128``
   * - pre-swizzled
     - -5
     - ``M <= 128`` and ``N >= 2048``: 14-37% faster

``small_m_hint`` is the smallest M the weight will serve; ``recommend_wpack(small_m_hint, N, K)``
makes the choice and the measured crossover on 7168x5120 is at M=128.

Where it stands
---------------

Measured on the 253 gfx1201 shapes that also have a reference row in those PR tables, cold weight,
median of 11 rounds:

.. list-table::
   :header-rows: 1
   :widths: 55 20

   * - metric
     - value
   * - shapes faster than the reference
     - 189 of 253
   * - geomean speedup over those
     - 1.40x
   * - best single shape
     - 2.41x
   * - peak throughput
     - 257 TFLOP/s

Everything above M=1024 is faster (89 of 89 shapes). Below M=256 the shapes run in 15-40 us, where
kernel launch and the cold weight read dominate and the arithmetic is under 5% of the time; no tile
choice moves them more than a few percent, and they are listed in the untuned tables rather than
claimed.

Scope
-----

This is a separate entry point and is not wired into ``gemm_a8w8_blockscale``'s libtype dispatch.
That operator takes real scales and computes a different function (in-kernel block scaling); it is
unchanged.

Files
-----

* ``docs/examples/opus_fp8_fold_a8w8/example_fp8_fold_a8w8.py`` - runnable end-to-end demo
* ``docs/examples/opus_fp8_fold_a8w8/README.md`` - the same material in markdown, for GitHub browsing
* kernel: ``csrc/opus_fp8_fold_a8w8_gfx1201/``
* API: ``aiter/ops/opus/opus_fp8_fold_a8w8_gfx1201.py``
* test: ``op_tests/test_opus_fp8_fold_a8w8_gfx1201.py``
* tuned tables: ``aiter/configs/a8w8_blockscale_fp8_fold_*.csv`` and
  ``aiter/configs/model_configs/a8w8_blockscale_fp8_fold_*.csv``
