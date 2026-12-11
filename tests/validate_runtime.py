"""Load the exact release ZIP in an isolated ComfyUI CPU runtime and exercise it."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import resource
import shutil
import stat
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile


CLASS_ID = "ImagePosterize+"
PACKAGE_ID = "comfyui-image-posterize-native"
NATIVE_FILE = "_posterize.so"
CGROUP = Path("/sys/fs/cgroup")


def unpack(archive, destination, require_manifest):
    with ZipFile(archive) as source:
        names = set(source.namelist())
        if not {"__init__.py", "pyproject.toml", NATIVE_FILE} <= names:
            raise ValueError("The archive is missing the node entry point or native library")
        if {"install.py", "requirements.txt", "prestartup_script.py"} & names:
            raise ValueError("The archive contains an install or pre-start entry point")
        if "comfy-nodes.json" in names:
            manifest = json.loads(source.read("comfy-nodes.json"))
            assert [node["id"] for node in manifest["nodes"]] == [CLASS_ID]
        elif require_manifest:
            raise ValueError("The final ZIP is missing comfy-nodes.json")

        for entry in source.infolist():
            member = PurePosixPath(entry.filename)
            if (
                member.is_absolute()
                or ".." in member.parts
                or "\\" in entry.filename
                or stat.S_ISLNK(entry.external_attr >> 16)
            ):
                raise ValueError(f"Unsupported ZIP member: {entry.filename}")
            output = destination.joinpath(*member.parts)
            if entry.is_dir():
                output.mkdir(parents=True, exist_ok=True)
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            with source.open(entry) as contents, output.open("xb") as target:
                shutil.copyfileobj(contents, target)


def memory_events():
    try:
        return dict(line.split() for line in (CGROUP / "memory.events").read_text().splitlines())
    except FileNotFoundError:
        return {}


def assert_native_library(path):
    # ELF64, little-endian, shared object, x86-64.
    header = path.read_bytes()[:20]
    assert header[:6] == b"\x7fELF\x02\x01" and header[16:20] == bytes((3, 0, 62, 0))
    assert any(line.endswith(str(path)) for line in Path("/proc/self/maps").read_text().splitlines())


def upstream(image, threshold):
    return (image.mean(dim=3, keepdim=True) > threshold).float().repeat(1, 1, 1, 3)


def run_parity(node, module, torch, native_path):
    assert module._posterize_native.cache_info().currsize == 0, "Library loaded during node registration"
    assert str(native_path) not in Path("/proc/self/maps").read_text()
    generator = torch.Generator().manual_seed(73487)
    smooth = torch.rand((2, 13, 19, 3), generator=generator)
    strided = smooth.transpose(1, 2)
    assert not strided.is_contiguous()
    edges = torch.tensor(
        [
            0.0,
            0.4999999701976776,
            0.5,
            0.5000000596046448,
            1.0,
            float("nan"),
            float("-inf"),
            float("inf"),
        ],
        dtype=torch.float32,
    ).view(1, 1, -1, 1)
    run = node.execute
    thresholds = (0.0, 0.25, 0.5, 0.50011, 1.0, float("nan"))
    with patch.object(module, "_posterize_native", wraps=module._posterize_native) as bridge:
        for samples in (smooth, strided, edges, smooth[:, :, :, :1]):
            for threshold in thresholds:
                (actual,) = run(samples, threshold)
                assert actual.dtype == torch.float32 and actual.device.type == "cpu" and actual.is_contiguous()
                assert torch.equal(actual, upstream(samples, threshold)), (samples.shape, threshold)
        assert bridge.call_count == 4 * len(thresholds)
        assert_native_library(native_path)
        (result,) = run(smooth[:, :0], 0.5)
        assert tuple(result.shape) == (2, 0, 19, 3) and bridge.call_count == 4 * len(thresholds)
    print("PASS exact float32 parity, striding, threshold ties, NaN, and native *.so usage; empty image accepted", flush=True)

    with patch.object(module, "_posterize_native", side_effect=AssertionError("Unsupported dtype reached C")):
        for dtype in (torch.float16, torch.bfloat16, torch.float64):
            for samples in (strided.to(dtype), edges.to(dtype)):
                for threshold in thresholds:
                    (actual,) = run(samples, threshold)
                    assert torch.equal(actual, upstream(samples, threshold)), (dtype, threshold)
    print("PASS exact float16, bfloat16 and float64 fallback parity", flush=True)


def expect_ram_pressure(node, memory, image):
    try:
        node.execute(image, 0.5)
    except memory.RAMPressureInterrupt as error:
        assert "Image Posterize" in str(error), str(error)
    else:
        raise AssertionError("Over-budget Image Posterize call was accepted")


def run_budget(node, memory, torch):
    fixture = torch.full((1, 5, 17, 3), 0.75)
    with patch.object(memory, "check_cpu_allocation", wraps=memory.check_cpu_allocation) as guard:
        (expected,) = node.execute(fixture, 0.5)
    limit = guard.call_args.args[0]
    total = memory.system_memory.virtual_memory_total()
    huge_input = fixture[:1, :1, :1].expand(1, 1, total // 12 + 1, 3)

    with (
        patch.object(torch.Tensor, "mean", side_effect=AssertionError("mean reached before RAM rejection")),
        patch.object(torch, "empty", side_effect=AssertionError("output allocated before RAM rejection")),
    ):
        with patch.object(memory.system_memory, "virtual_memory_available", return_value=limit - 1):
            expect_ram_pressure(node, memory, fixture)
        # Only expands the shape metadata; no huge storage is allocated for this input.
        expect_ram_pressure(node, memory, huge_input)

    with patch.object(memory.system_memory, "virtual_memory_available", return_value=limit):
        (actual,) = node.execute(fixture, 0.5)
        assert torch.equal(actual, expected)
    print(f"PASS CPU budget at {limit} marginal bytes and real-limit rejection before any allocation", flush=True)


def run_workflow(execution, server, loop, memory, Image, node_type, input_dir, output_dir):
    colors = [(0, 0, 0), (128, 128, 128), (255, 255, 255), (255, 0, 0)]
    fixture = "posterize-fixture.png"
    with Image.new("RGB", (2, 2)) as image:
        image.putdata(colors)
        image.save(input_dir / fixture)

    runner = execution.PromptExecutor(
        server, cache_args={"lru": 0, "ram": 0, "ram_inactive": 0}, asset_manager=server.asset_manager
    )
    original_execute = node_type.execute

    def execute_under_pressure(self, image, threshold):
        # Only constrain this node, so LoadImage can still allocate its tiny fixture.
        with patch.object(memory.system_memory, "virtual_memory_available", return_value=0):
            return original_execute(self, image, threshold)

    for phase, threshold in (("before", 0.25), ("over-limit", 0.50), ("after", 0.75)):
        prompt = {
            "1": {"class_type": "LoadImage", "inputs": {"image": fixture}},
            "2": {"class_type": CLASS_ID, "inputs": {"image": ["1", 0], "threshold": threshold}},
            "3": {
                "class_type": "SaveImage",
                "inputs": {"images": ["2", 0], "filename_prefix": f"posterize-{phase}"},
            },
        }
        prompt_id = str(uuid4())
        valid, error, outputs, node_errors = loop.run_until_complete(execution.validate_prompt(prompt_id, prompt, None))
        assert valid, (error, node_errors)
        if phase == "over-limit":
            with patch.object(node_type, "execute", execute_under_pressure):
                loop.run_until_complete(runner.execute_async(prompt, prompt_id, execute_outputs=outputs))
            assert not runner.success and any(
                event == "execution_error"
                and str(detail.get("node_id")) == "2"
                and "Image Posterize" in detail.get("exception_message", "")
                for event, detail in runner.status_messages
            ), runner.status_messages
            assert not list(output_dir.glob("posterize-over-limit_*.png"))
            print("PASS actual workflow reached the node's RAM rejection", flush=True)
            continue

        loop.run_until_complete(runner.execute_async(prompt, prompt_id, execute_outputs=outputs))
        assert runner.success, runner.status_messages
        saved = runner.history_result["outputs"]["3"]["images"][0]
        values = [255 if sum(pixel) / 765 > threshold else 0 for pixel in colors]
        expected = [(value,) * 3 for value in values]
        with Image.open(output_dir / saved["subfolder"] / saved["filename"]) as image:
            assert image.mode == "RGB" and image.size == (2, 2)
            assert list(image.getdata()) == expected
        print(f"PASS actual LoadImage → ImagePosterize+ → SaveImage workflow {phase} rejection", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--allow-missing-manifest", action="store_true", help="Only for the preliminary ZIP")
    args = parser.parse_args()

    with args.archive.open("rb") as archive:
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
    assert digest == args.sha256.lower(), (digest, args.sha256)
    events_before = memory_events()

    with TemporaryDirectory(prefix="posterize-runtime-") as base:
        runtime = Path(base)
        package = runtime / "custom_nodes" / PACKAGE_ID
        package.mkdir(parents=True)
        unpack(args.archive, package, not args.allow_missing_manifest)

        core = args.comfy_root.resolve()
        sys.path.insert(0, str(core))
        sys.argv = [
            str(core / "main.py"), "--offline", "--cpu", "--disable-auto-launch",
            "--disable-all-custom-nodes", "--base-directory", base,
        ]
        os.chdir(core)

        import main as comfy_main
        import execution
        import folder_paths
        import nodes
        import torch
        from comfy import memory_management
        from PIL import Image

        folder_paths.folder_names_and_paths["custom_nodes"] = ([str(package.parent)], set())
        comfy_main.args.whitelist_custom_nodes = [package.name]
        loop, server, _ = comfy_main.start_comfyui()
        try:
            node_type = nodes.NODE_CLASS_MAPPINGS[CLASS_ID]
            module = sys.modules[node_type.__module__]
            assert Path(module.__file__).resolve() == package.resolve() / "__init__.py"
            run_parity(node_type(), module, torch, package / NATIVE_FILE)
            run_budget(node_type(), memory_management, torch)
            run_workflow(
                execution, server, loop, memory_management, Image, node_type,
                Path(folder_paths.get_input_directory()), Path(folder_paths.get_output_directory()),
            )
        finally:
            server.asset_manager.shutdown()
            loop.close()

    events_after = memory_events()
    if "oom_kill" in events_before and "oom_kill" in events_after:
        assert events_after["oom_kill"] == events_before["oom_kill"]
        print(f"PASS memory.max={(CGROUP / 'memory.max').read_text().strip()} "
              f"memory.peak={(CGROUP / 'memory.peak').read_text().strip()} oom_kill_delta=0", flush=True)
    print(f"PASS posterize archive {digest} max_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} ({sys.platform})")


if __name__ == "__main__":
    main()
