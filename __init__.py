"""Offline ImagePosterize+ from ComfyUI Essentials, using ComfyUI's PyTorch."""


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
            return ((grayscale > threshold).float().repeat(1, 1, 1, 3),)


NODE_CLASS_MAPPINGS = {"ImagePosterize+": ImagePosterize}
NODE_DISPLAY_NAME_MAPPINGS = {"ImagePosterize+": "Image Posterize"}
