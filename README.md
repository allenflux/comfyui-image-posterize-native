# ComfyUI Image Posterize (Native)

A Linux x86-64 build of the `ImagePosterize+` node from ComfyUI Essentials. It converts an image to black or white by comparing its mean channel value with a threshold. Workflows keep the original `ImagePosterize+` class ID, `image` and `threshold` inputs, and `IMAGE` output.

Use this node with the compatible Allenflux ComfyUI runtime. The Registry ZIP carries the precompiled Rust library. Installation requires no additional Python packages or compiler. The node processes CPU image tensors. Install either this node or the full upstream Essentials pack in a given ComfyUI instance to avoid duplicate registrations for `ImagePosterize+`.

## Build the library

Build on Linux x86-64. The release builder uses Rust 1.85.1 on Debian Bookworm and the release runs in an Ubuntu 24.04 image.

```sh
cargo test --locked --offline --manifest-path native/Cargo.toml
cargo build --release --locked --offline --manifest-path native/Cargo.toml
cp native/target/release/libposterize.so _posterize.so
```

When publishing a ZIP, stage `__init__.py`, `_posterize.so`, `pyproject.toml`, `comfy-nodes.json`, `LICENSE`, `README.md`, and `PACKAGING.md` at the archive root. Build with the Registry's `scripts/node_pack.py build`, then verify that exact archive with `scripts/verify_node_pack_runtime.py --require-manifest`. The runtime test in `tests/validate_runtime.py` compares output against upstream and checks memory rejection and recovery.

## Upstream and license

Adapted from [Matteo Spinelli's ComfyUI Essentials](https://github.com/cubiq/ComfyUI_essentials/tree/9d9f4bedfc9f0321c19faf71855e228c93bd0dc9) at commit `9d9f4bedfc9f0321c19faf71855e228c93bd0dc9`, under the [MIT license](LICENSE).
