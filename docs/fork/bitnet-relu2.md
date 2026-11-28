# BitNet b1.58 2B4T: relu2 and exact sparse decode (`LLAMA_BITNET_RELU2=1`, `LLAMA_BITNET_SPARSE=5`)

## What it does

BitNet b1.58 2B4T was trained with a squared ReLU in its FFN (`hidden_act = relu2` in its config), but llama.cpp's BitNet graph builds the FFN with SiLU. With `LLAMA_BITNET_RELU2=1` the graph uses relu2. This changes the output, by design: it is a correctness fix. Unset, the graph is stock's.

relu2 makes the FFN sparse: every gate output at or below zero becomes exactly zero. `LLAMA_BITNET_SPARSE=5` (which implies relu2) uses that at one-token decode: `ffn_up` rows whose gate is zero are skipped, and `ffn_down` reads only the columns whose quantised input is nonzero. Each FFN unit's up row and down column are stored together as one bundle of about 1.3 KB, so a live unit is one contiguous read. The kernels compute the same integer sums and the same per-block float fold as the dense TQ2_0 path, so the output equals the dense relu2 graph byte for byte. With the switch set, `ffn_up` and `ffn_down` stay out of the repack buffer.

Modes 1 to 4 are ablations (1: sparse up and down without bundles; 2: up only; 3: down only; 4: the dense relu2 graph in the plain layout).

Files: `src/models/bitnet.cpp`, `src/llama-model-loader.cpp`, `ggml/src/ggml-cpu/bitnet-sparse.cpp`.

## Measured result

Hardware: NVIDIA DGX Spark (GB10), Cortex-X925 cores. BitNet b1.58 2B4T, TQ2_0.

| | Result |
|---|---|
| `LLAMA_BITNET_RELU2=1`, WikiText-2 perplexity | 14.74 (stock SiLU: 88.48) |
| `LLAMA_BITNET_SPARSE=5`, decode, 5 threads | 1.19x the dense relu2 graph |
| `LLAMA_BITNET_SPARSE=5`, decode, 1 thread | 1.06x the dense relu2 graph |

Exactness: `LLAMA_BITNET_SPARSE=5` is byte-identical to `LLAMA_BITNET_RELU2=1`. Neither is byte-identical to stock, because stock uses the wrong activation.

## Reproduce

```sh
LLAMA_BITNET_RELU2=1 ./build/bin/llama-perplexity -m bitnet-b1.58-2b4t-tq2_0.gguf -f wiki.test.raw
LLAMA_BITNET_RELU2=1 ./build/bin/llama-bench -m bitnet-b1.58-2b4t-tq2_0.gguf -t 5 -p 0 -n 128
LLAMA_BITNET_SPARSE=5 ./build/bin/llama-bench -m bitnet-b1.58-2b4t-tq2_0.gguf -t 5 -p 0 -n 128
```
