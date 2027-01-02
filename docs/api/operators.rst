Core Operators
==============

RMSNorm
-------

.. autofunction:: aiter.rmsnorm

Root Mean Square Layer Normalization, commonly used in LLMs like Llama.

**Parameters:**

* **x** (*torch.Tensor*) - Input tensor of shape ``(..., hidden_dim)``
* **weight** (*torch.Tensor*) - Scaling weights of shape ``(hidden_dim,)``
* **eps** (*float*, optional) - Epsilon for numerical stability. Default: ``1e-6``

**Returns:**

* **output** (*torch.Tensor*) - Normalized tensor with same shape as input

**Example:**

.. code-block:: python

   import torch
   import aiter

   x = torch.randn(2, 1024, 4096, device='cuda', dtype=torch.float16)
   weight = torch.ones(4096, device='cuda', dtype=torch.float16)

   output = aiter.rmsnorm(x, weight, eps=1e-6)

LayerNorm
---------

.. autofunction:: aiter.layernorm

Standard layer normalization with optional bias.

**Parameters:**

* **x** (*torch.Tensor*) - Input tensor ``(..., hidden_dim)``
* **weight** (*torch.Tensor*) - Weights ``(hidden_dim,)``
* **bias** (*torch.Tensor*, optional) - Bias ``(hidden_dim,)``
* **eps** (*float*, optional) - Epsilon. Default: ``1e-5``

**Returns:**

* **output** (*torch.Tensor*) - Normalized output

SoftMax
-------

.. autofunction:: aiter.softmax

Optimized softmax operation with optional masking.

**Parameters:**

* **x** (*torch.Tensor*) - Input tensor
* **dim** (*int*) - Dimension to apply softmax
* **mask** (*torch.Tensor*, optional) - Attention mask

**Returns:**

* **output** (*torch.Tensor*) - Softmax output

GELU
----

.. autofunction:: aiter.gelu

Fast GELU activation function.

**Parameters:**

* **x** (*torch.Tensor*) - Input tensor
* **approximate** (*str*, optional) - Approximation method. Options: ``'none'``, ``'tanh'``. Default: ``'none'``

**Returns:**

* **output** (*torch.Tensor*) - GELU output

**Example:**

.. code-block:: python

   import torch
   import aiter

   x = torch.randn(2, 1024, 4096, device='cuda', dtype=torch.float16)

   # Exact GELU
   output_exact = aiter.gelu(x)

   # Fast approximate GELU
   output_approx = aiter.gelu(x, approximate='tanh')

SwiGLU
------

.. autofunction:: aiter.swiglu

Swish-Gated Linear Unit activation.

**Parameters:**

* **x** (*torch.Tensor*) - Input tensor ``(..., 2 * hidden_dim)``
* **dim** (*int*, optional) - Dimension to split. Default: ``-1``

**Returns:**

* **output** (*torch.Tensor*) - SwiGLU output ``(..., hidden_dim)``

Rotary Position Embedding (RoPE)
---------------------------------

.. autofunction:: aiter.apply_rotary_pos_emb

Apply rotary position embeddings to query and key tensors.

**Parameters:**

* **q** (*torch.Tensor*) - Query tensor ``(batch, seq_len, num_heads, head_dim)``
* **k** (*torch.Tensor*) - Key tensor ``(batch, seq_len, num_heads, head_dim)``
* **cos** (*torch.Tensor*) - Cosine embeddings ``(seq_len, head_dim // 2)``
* **sin** (*torch.Tensor*) - Sine embeddings ``(seq_len, head_dim // 2)``
* **position_ids** (*torch.Tensor*, optional) - Position indices

**Returns:**

* **q_rot** (*torch.Tensor*) - Rotated query
* **k_rot** (*torch.Tensor*) - Rotated key

**Example:**

.. code-block:: python

   import torch
   import aiter

   seq_len, head_dim = 1024, 64
   q = torch.randn(2, seq_len, 16, head_dim, device='cuda', dtype=torch.float16)
   k = torch.randn(2, seq_len, 16, head_dim, device='cuda', dtype=torch.float16)

   # Precompute RoPE embeddings
   cos, sin = aiter.precompute_rope_embeddings(seq_len, head_dim)

   # Apply rotation
   q_rot, k_rot = aiter.apply_rotary_pos_emb(q, k, cos, sin)

Sampling Operations
-------------------

Top-K Sampling
^^^^^^^^^^^^^^

.. autofunction:: aiter.top_k_sampling

Sample from top-k logits.

**Parameters:**

* **logits** (*torch.Tensor*) - Logits ``(batch, vocab_size)``
* **k** (*int*) - Number of top candidates
* **temperature** (*float*, optional) - Sampling temperature. Default: ``1.0``

**Returns:**

* **tokens** (*torch.Tensor*) - Sampled token IDs ``(batch,)``

Top-P (Nucleus) Sampling
^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: aiter.top_p_sampling

Nucleus sampling with probability threshold.

**Parameters:**

* **logits** (*torch.Tensor*) - Logits ``(batch, vocab_size)``
* **p** (*float*) - Cumulative probability threshold (0.0 to 1.0)
* **temperature** (*float*, optional) - Temperature. Default: ``1.0``

**Returns:**

* **tokens** (*torch.Tensor*) - Sampled tokens ``(batch,)``

Performance Notes
-----------------

All operators are optimized for AMD GPUs:

* **FP16/BF16 preferred**: Best performance on MI300X
* **Large batches**: Better GPU utilization
* **Fused operations**: Many ops fused into single kernels
* **In-place when possible**: Reduces memory allocations

Supported Data Types
---------------------

.. list-table::
   :header-rows: 1
   :widths: 30 25 25 20

   * - Operator
     - FP32
     - FP16
     - BF16
   * - rmsnorm
     - ✓
     - ✓ (fastest)
     - ✓
   * - layernorm
     - ✓
     - ✓ (fastest)
     - ✓
   * - gelu
     - ✓
     - ✓ (fastest)
     - ✓
   * - swiglu
     - ✓
     - ✓ (fastest)
     - ✓
   * - apply_rotary_pos_emb
     - ✓
     - ✓ (fastest)
     - ✓
   * - sampling ops
     - ✓
     - ✓
     - ✓

MoE on MXFP4 experts (gfx942)
-----------------------------

``aiter.ops.asm.moe_w4a16`` runs the experts of DeepSeek-V4-Pro and DeepSeek-V4.1-Flash on
a gfx942 GPU with 304 CUs: BF16 activations, MXFP4 weights, SiLU gate, 6 of 384 experts
per token. All tensors are on one GPU, and ``x`` and the weights are contiguous;
``moe_w4a16`` and ``moe_w4a16_from_logits`` raise ``ValueError`` for anything else.

.. autofunction:: aiter.ops.asm.moe_w4a16.moe_w4a16_prepare

Rewrites the weights and scales in place. Call it once per weight, before the first run.

* **w1** (*torch.Tensor*) - uint8 ``(experts, 2 * inter, hidden // 2)``: the gate rows, then
  the up rows, two codes per byte
* **w2** (*torch.Tensor*) - uint8 ``(experts, hidden, inter // 2)``
* **w1_scale**, **w2_scale** (*torch.Tensor*) - uint8, the exponent (bias 127) of each 32
  columns

Returns ``False`` and changes nothing if a scale of a nonzero block is out of range, or if
intermediate 2304 comes with fewer than 384 experts.

.. autofunction:: aiter.ops.asm.moe_w4a16.moe_w4a16

* **x** (*torch.Tensor*) - BF16 ``(rows, hidden)``
* **w1**, **w1_scale**, **w2**, **w2_scale** (*torch.Tensor*) - As rewritten by
  ``moe_w4a16_prepare``
* **topk_weights**, **topk_ids** (*torch.Tensor*) - ``(rows, 6)``
* **expert_map** (*torch.Tensor*, optional) - ``(384,)``, global expert id to local index, -1
  for an expert of another rank. Required with fewer than 384 experts.

``moe_w4a16_supports(hidden, inter, topk, experts, act_limit)`` tells whether this GPU runs a
shape; ``act_limit`` is the clamp of the activation.

.. autofunction:: aiter.ops.asm.moe_w4a16.moe_w4a16_from_logits

Also does the routing, for hidden 5120, intermediate 2304 and 1 to 16 rows. A token goes to
the 6 experts with the largest ``sqrt(softplus(logits)) + bias``. Their weights are
``sqrt(softplus(logits))``, without the bias, divided by their sum over the 6 and multiplied
by ``routed_scale``.

* **x**, **w1**, **w1_scale**, **w2**, **w2_scale** (*torch.Tensor*) - As for ``moe_w4a16``,
  with all 384 experts
* **logits** (*torch.Tensor*) - FP32 ``(rows, 384)``
* **bias** (*torch.Tensor*) - FP32 ``(384,)``

``moe_w4a16_takes_logits(hidden, inter, rows)`` tells whether it takes a call.

MXFP8 linear on BF16 activations (gfx942)
-----------------------------------------

.. autofunction:: aiter.ops.asm.gemm_w8a16.gemm_w8a16

``F.linear`` on an MXFP8 weight, with the bits it gives on the BF16 copy of that weight.

* **x** (*torch.Tensor*) - BF16 ``(rows, k)``
* **w** (*torch.Tensor*) - ``(n, k)`` E4M3 codes, uint8 or float8_e4m3fn, without NaN
* **w_scale** (*torch.Tensor*) - uint8 ``(n, k // 32)``, the exponent (bias 127) of each 32
  columns, from 16 to 134. The 32 rows of a block share their scales.

``gemm_w8a16_supports(n, k)`` tells whether this GPU runs a weight. The values of ``w`` and
``w_scale`` are not checked.

See Also
--------

* :doc:`../tutorials/normalization` - Normalization tutorial
* :doc:`../tutorials/custom_ops` - Adding custom operators
* :doc:`gemm` - Matrix multiplication operations
