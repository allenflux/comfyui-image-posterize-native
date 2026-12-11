"""Offline Linux build of the ImagePosterize+ node from ComfyUI_essentials."""

from functools import lru_cache


@lru_cache(maxsize=1)
def _posterize_native():
    from ctypes import CDLL, c_float, c_int, c_size_t, c_void_p
    from pathlib import Path
    import platform

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Image Posterize's native library requires Linux x86-64")
    path = Path(__file__).with_name("_posterize.so")
    try:
        function = CDLL(str(path)).posterize_rgb_v1
    except (OSError, AttributeError) as error:
        raise RuntimeError(f"Cannot load Image Posterize's Linux x86-64 library: {error}") from error
    function.argtypes = (c_void_p, c_size_t, c_float, c_void_p)
    function.restype = c_int
    return function


class ImagePosterize:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "threshold": ("FLOAT", {"default": 0.50, "min": 0.00, "max": 1.00, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "essentials/image processing"

    def execute(self, image, threshold):
        import torch
        from comfy.memory_management import check_cpu_allocation

        if image.ndim != 4 or image.shape[-1] < 1 or not image.is_floating_point():
            raise ValueError("Image Posterize expects a floating-point [batch, height, width, channels] image")
        if image.device.type != "cpu" or image.layout != torch.strided:
            raise ValueError("Image Posterize expects a strided CPU image tensor")

        pixels = image.shape[0] * image.shape[1] * image.shape[2]
        element_size = image.element_size()
        # Cover an input-sized promotion buffer, the reduction, threshold and the RGB output.
        required = image.numel() * max(element_size, 4) + pixels * (element_size + 5 + 12)
        check_cpu_allocation(required, "cpu", "Image Posterize")

        with torch.no_grad():
            grayscale = image.mean(dim=-1, keepdim=True)
            if grayscale.dtype != torch.float32:
                # Torch rounds the scalar to the input dtype before comparing.
                return ((grayscale > threshold).float().repeat(1, 1, 1, 3),)
            output = torch.empty((*image.shape[:3], 3), dtype=torch.float32, device="cpu")
            if pixels:
                native = _posterize_native()
                grayscale = grayscale.contiguous()
                status = native(grayscale.data_ptr(), pixels, threshold, output.data_ptr())
                if status:
                    raise RuntimeError(f"Image Posterize's native library rejected the buffer (code {status})")
            return (output,)


NODE_CLASS_MAPPINGS = {"ImagePosterize+": ImagePosterize}
NODE_DISPLAY_NAME_MAPPINGS = {"ImagePosterize+": "Image Posterize"}
