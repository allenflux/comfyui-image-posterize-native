# ComfyUI Image Posterize

An offline build of the `ImagePosterize+` node from ComfyUI Essentials. It converts an image to black or white by comparing its mean channel value with a threshold. Workflows use the original `ImagePosterize+` class ID, `image` and `threshold` inputs, and `IMAGE` output.

Version 1.0.1 uses the PyTorch already available in the Allenflux ComfyUI process. The node processes CPU image tensors and checks available RAM before allocating the channel reduction or output. Install either this node or the full upstream Essentials pack in a given ComfyUI instance to avoid duplicate registrations for `ImagePosterize+`.

## Package the node

Stage `__init__.py`, `pyproject.toml`, `comfy-nodes.json`, `LICENSE`, `README.md`, and `PACKAGING.md` at the archive root. Build with the Registry's `scripts/node_pack.py build`, then verify that exact archive with `scripts/verify_node_pack_runtime.py --require-manifest`. The runtime test in `tests/validate_runtime.py` compares output against upstream and checks memory rejection and recovery.

The Registry's package ID is `comfyui-image-posterize-native`. The original 1.0.0 remains the Rust release for Linux x86-64.

## Upstream and license

Adapted from [Matteo Spinelli's ComfyUI Essentials](https://github.com/cubiq/ComfyUI_essentials/tree/9d9f4bedfc9f0321c19faf71855e228c93bd0dc9) at commit `9d9f4bedfc9f0321c19faf71855e228c93bd0dc9`, under the [MIT license](LICENSE).
