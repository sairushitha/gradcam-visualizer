# Grad-CAM Visualizer

A small, dependency-light CLI tool that computes and overlays **Grad-CAM saliency maps** on images for any PyTorch CNN classifier.

Built as a generalization of the explainability techniques from my master's thesis, **NeuroGAT-LM** (multimodal neuroimaging diagnosis) — there I used Grad-CAM to make brain-scan predictions auditable by radiologists. This tool extracts that idea into a standalone, model-agnostic utility that works with any `torchvision` CNN, not just medical images.

## Why

A prediction without a reason isn't trustworthy — especially in domains like medicine. Grad-CAM answers a simple, important question: **"where did the model actually look?"** This is a cheap, model-agnostic way to make any CNN's decision auditable, without retraining or architecture changes.

## Usage

```bash
pip install torch torchvision pillow numpy

python gradcam_visualizer.py --image path/to/image.jpg --model resnet18 --target-layer layer4
```

This saves `path/to/image_gradcam.png` — the original image with a red-hot overlay showing which regions most influenced the model's top prediction.

### Options

| Flag | Default | Description |
|---|---|---|
| `--image` | required | Path to input image |
| `--model` | `resnet18` | Any `torchvision.models` name (resnet50, densenet121, etc.) |
| `--target-layer` | `layer4` | Dotted layer name to hook for activations/gradients |
| `--class-idx` | auto | Force a specific class index instead of the top prediction |
| `--out` | auto | Output path |

## How it works

1. Registers a forward hook (captures activations) and a backward hook (captures gradients) on the target convolutional layer.
2. Runs a forward pass, takes the predicted class's score, and backpropagates.
3. Global-average-pools the gradients into per-channel importance weights.
4. Weights the activation maps, applies ReLU, and normalizes — that's the Grad-CAM heatmap.
5. Resizes the heatmap to the original image and blends it as a translucent overlay.

## Stack
PyTorch · torchvision · Pillow · NumPy

---
Built by Sai Rushitha Bhimavarapu — AI Engineer · Dallas, TX
