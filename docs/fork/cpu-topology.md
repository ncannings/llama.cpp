# Thread placement on heterogeneous Arm CPUs (`--cpu-topology`)

## What it does

On CPUs that mix big and small cores, decode is a barrier-synchronised loop, so every step waits for the slowest thread. With the default thread count, the small cores set the pace. Linux reports each core's relative speed in `/sys/devices/system/cpu/cpu*/cpu_capacity`, but nothing in llama.cpp reads it.

With `--cpu-topology` (or `LLAMA_ARG_CPU_TOPOLOGY=1`):

- the high-capacity cores are found from `cpu_capacity` (split at the largest capacity step);
- the default thread count becomes the number of big cores, and the generation pool gets their affinity mask (not strict, so the OS can still move threads within the set);
- big cores that another process keeps at least 50 per cent busy (a 50 ms `/proc/stat` sample) are dropped from the mask;
- an explicit `-C`/`-Cr`, or a thread count above the number of big cores, is left alone;
- `llama-bench` reads `LLAMA_ARG_CPU_TOPOLOGY=1` and applies the same placement.

Off by default. On homogeneous CPUs, or without `cpu_capacity`, nothing changes. No kernel changes: the output is unchanged.

Files: `common/common.cpp`, `common/arg.cpp`, `tools/llama-bench/llama-bench.cpp`.

## Measured result

Hardware: NVIDIA DGX Spark (GB10): 10 Cortex-X925 cores at capacity 997 and 10 Cortex-A725 at 718. Single-sequence decode, the default 20 threads against 10 threads on the X925 cores, same binary.

| Model | Ratio |
|---|---|
| BitNet b1.58 2B4T TQ2_0 | 1.67x |
| BitNet b1.58 2B4T TQ1_0 | 1.63x |
| BitNet b1.58 2B4T Q4_0 | 2.46x |
| BitNet b1.58 2B4T Q8_0 | 1.62x |
| BitNet b1.58 2B4T F16 | 1.90x |
| Qwen2.5-1.5B Q8_0 | 2.08x |
| Qwen2.5-1.5B Q4_0 | 1.94x |
| Qwen2.5-3B Q8_0 | 1.59x |

The same speed is available by hand with `-t 10 -C <mask>`. This change makes it one flag and keeps it correct when other processes share the machine: on a shared machine, one busy core in the mask cut decode from 27.7 to 8.4 tok/s, which is why busy cores are dropped.

## Reproduce

```sh
./build/bin/llama-bench -m bitnet-b1.58-2b4t-tq2_0.gguf -p 0 -n 128
LLAMA_ARG_CPU_TOPOLOGY=1 ./build/bin/llama-bench -m bitnet-b1.58-2b4t-tq2_0.gguf -p 0 -n 128
```
