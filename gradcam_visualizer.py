"""
gradcam_visualizer.py

A small, dependency-light tool to compute and overlay Grad-CAM saliency maps
on images for any PyTorch CNN classifier. Built as a standalone extension of
the explainability work in my thesis (NeuroGAT-LM), generalized to work with
any torchvision-style model — not just medical images.

Usage:
    python gradcam_visualizer.py --image path/to/image.jpg --model resnet18 --target-layer layer4

What it does:
    1. Loads a pretrained (or user-supplied) CNN.
    2. Runs a forward pass and hooks the target convolutional layer.
    3. Computes gradients of the predicted class w.r.t. that layer's activations.
    4. Builds the Grad-CAM heatmap and overlays it on the original image.
    5. Saves the result next to the input image.

Why this matters (the idea behind it):
    A prediction without a reason is not trustworthy, especially in domains
    like medical imaging. Grad-CAM answers "where did the model look?" —
    a cheap, model-agnostic way to make any CNN's decision auditable.
"""
import argparse
import sys

import torch
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
import numpy as np


class GradCAM:
    """Computes Grad-CAM for a given model and target layer."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model.eval()
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, input_tensor: torch.Tensor, class_idx: int = None) -> np.ndarray:
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        score = output[:, class_idx]
        score.backward()

        # Global-average-pool the gradients -> per-channel importance weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam, class_idx


def get_target_layer(model: torch.nn.Module, layer_name: str) -> torch.nn.Module:
    """Resolve a dotted layer name (e.g. 'layer4') to the actual module."""
    module = model
    for part in layer_name.split("."):
        module = getattr(module, part)
    return module


def load_model(name: str) -> torch.nn.Module:
    """Load a torchvision model by name, pretrained on ImageNet by default."""
    if not hasattr(models, name):
        raise ValueError(f"Unknown model '{name}'. Try resnet18, resnet50, densenet121, etc.")
    weights_attr = name.upper() + "_Weights"
    ctor = getattr(models, name)
    try:
        weights_enum = getattr(models, weights_attr)
        return ctor(weights=weights_enum.DEFAULT)
    except AttributeError:
        return ctor(pretrained=True)


def overlay_heatmap(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Resize the CAM to image size and blend it as a red-hot overlay."""
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
    cam_arr = np.array(cam_img).astype(np.float32) / 255.0

    heatmap = np.zeros((*cam_arr.shape, 3), dtype=np.float32)
    heatmap[..., 0] = cam_arr            # red channel = activation strength
    heatmap[..., 1] = cam_arr * 0.25
    heatmap = (heatmap * 255).astype(np.uint8)
    heatmap_img = Image.fromarray(heatmap)

    return Image.blend(image.convert("RGB"), heatmap_img, alpha)


def main():
    parser = argparse.ArgumentParser(description="Grad-CAM visualizer for any torchvision CNN.")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--model", default="resnet18", help="torchvision model name")
    parser.add_argument("--target-layer", default="layer4", help="Dotted layer name to hook")
    parser.add_argument("--out", default=None, help="Output path (default: <image>_gradcam.png)")
    parser.add_argument("--class-idx", type=int, default=None, help="Force a specific class index")
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")
    preprocess = T.Compose([
        T.Resize(256), T.CenterCrop(224), T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = preprocess(image).unsqueeze(0)

    model = load_model(args.model)
    target_layer = get_target_layer(model, args.target_layer)
    cam_engine = GradCAM(model, target_layer)

    cam, class_idx = cam_engine(input_tensor, class_idx=args.class_idx)
    result = overlay_heatmap(image.resize((224, 224)), cam)

    out_path = args.out or args.image.rsplit(".", 1)[0] + "_gradcam.png"
    result.save(out_path)
    print(f"Predicted class index: {class_idx}")
    print(f"Saved Grad-CAM overlay to: {out_path}")


if __name__ == "__main__":
    sys.exit(main())
