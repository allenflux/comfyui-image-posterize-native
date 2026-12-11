# Packaging and runtime

Version 1.0.1 uses the main ComfyUI process's PyTorch for the channel mean, strict threshold comparison, and RGB expansion. It accepts strided CPU image batches with floating-point samples and returns contiguous RGB float32 output. The operations preserve upstream's dtype-specific reduction and scalar rounding.

The node registers its class and schema at startup. During execution it calls ComfyUI's CPU memory check before reduction or output allocation. Its budget covers the input-sized promotion buffer, reduction, boolean comparison, cast to float32 and RGB output. On an over-budget input, the workflow reports the estimated and available RAM before the node allocates its working buffers.

The checked-in schema describes the actual node registered by ComfyUI. The release acceptance uses exact ZIP SHA-256 for schema capture and install, compares output with upstream, and exercises normal execution, a memory-budget rejection and recovery in the same ComfyUI process.
