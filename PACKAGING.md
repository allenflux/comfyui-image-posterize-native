# Packaging and ABI

The Python node computes the channel mean in host PyTorch. This preserves PyTorch reduction and rounding. The Rust library receives a contiguous float32 gray buffer and writes each threshold result into three float32 channels. For other floating CPU dtypes the node retains the original PyTorch comparison to preserve scalar rounding.

`posterize_rgb_v1` accepts a read-only gray pointer, pixel count, float32 threshold and write-only RGB pointer. PyTorch owns both buffers. The buffers must remain live and non-overlapping for the duration of the call. There is no native allocation, Python ABI linkage or CUDA linkage.

The release target is Linux x86-64 with glibc under the Allenflux Ubuntu 24.04 ComfyUI image. The builder is `rust:1.85.1-slim-bookworm` at image digest `sha256:9f841bbe9e7d8e37ceb96ed907265a3a0df7f44e3737d0b100e7907a679acb36`. The ELF needs `libgcc_s.so.1`, `libc.so.6` and `ld-linux-x86-64.so.2`. Its directly referenced glibc symbol version is `GLIBC_2.2.5`.

The node loads the shared library on its first standard float32 execution. It checks CPU memory before reduction or output allocation, covering the input-sized promotion buffer, reduction, comparison scratch and RGB output. On an over-budget input, the workflow gets an error before the node allocates its working buffers.

The checked-in schema describes the actual node registered by ComfyUI. The release acceptance uses exact ZIP SHA-256 for schema capture and install, compares output with upstream, and exercises normal execution, a memory-budget rejection and recovery in the same ComfyUI process.
