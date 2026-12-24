# Hybrid CNN–Vision Transformer

**Multi-scale convolutional features, adaptive token embedding, and attention for CIFAR-10 classification.**

Clavino Ourizqi Rachmadi · Naufal Rahfi Anugerah · 2025

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Training notebook](hybrid-cnn-vit.ipynb) · [Optuna configuration](vit-hybrid-optuna/optuna_best.json)

## Experiment at a glance

| Best recorded test accuracy | Final-epoch test macro F1 | Trainable parameters |
| :---: | :---: | :---: |
| **88.01%** | **0.8782** | **4,709,770** |

These are historical outputs from the notebook's November 2025 run, not a new benchmark. The test split was used for tuning and model selection; the 88.01% is consequently a selected test-set result, not an independent estimate of generalization.

## Method

The model combines an ImageNet-pretrained CNN backbone with a custom transformer encoder. Instead of dividing the original RGB image into fixed patches, it extracts features from three CNN stages, projects and aligns them to a common spatial grid, and tokenizes the fused feature map.

```mermaid
flowchart LR
    X["CIFAR-10 image<br/>3 × 32 × 32"] --> B["EfficientNet-B0<br/>or ResNet-18"]
    B --> F1["Early feature tap"]
    B --> F2["Mid feature tap"]
    B --> F3["Deep feature tap"]
    F1 --> A["1×1 projections<br/>bilinear alignment"]
    F2 --> A
    F3 --> A
    A --> C["Concatenate<br/>1×1 conv + BN + ReLU"]
    C --> P["Adaptive patch embedding<br/>1×1 conv + flatten"]
    P --> T["CLS token + interpolated<br/>positional embeddings"]
    T --> E["Transformer encoder blocks<br/>pre-norm attention + MLP"]
    E --> H["LayerNorm + CLS<br/>MLP classifier"]
    H --> Y["10 class logits"]
```

- **CNN backbone:** EfficientNet-B0 feature taps at indices 2, 4 and 6 (24, 80, 192 channels), or ResNet-18 layers 2, 3 and 4 (128, 256, 512 channels).
- **Feature fusion:** a learned 1×1 convolution per scale; bilinear alignment to the deepest map; channel concatenation and fusion convolution.
- **Token embedding:** spatial features are flattened into tokens, prepended with a learnable class token, and combined with learned positional embeddings interpolated to the current grid.
- **Transformer:** residual multi-head self-attention, LayerNorm, GELU MLP and dropout, followed by a classification head using the class token.
- **Spatial trade-off:** with the default downsampling and 32×32 inputs, the deepest spatial map can be as small as 1×1. The attention operates on the fused feature tokens rather than an independent dense sequence of original-image patches.

## Experimental workflow

```mermaid
flowchart TD
    D["CIFAR-10: 50,000 train / 10,000 test"] --> A["Train: crop, flip, AutoAugment<br/>Both splits: normalize"]
    A --> O["Optuna: sample backbone<br/>and model/training parameters"]
    O --> TR["Train trial: up to 15 epochs"]
    TR --> TE["Evaluate on test split<br/>macro metrics and loss"]
    TE --> S["Median pruning / early stopping<br/>Select highest test accuracy"]
    S --> R["Reinitialize and train best configuration<br/>30 epochs"]
    R --> K["Save best state dictionary<br/>and full final-epoch checkpoint"]
    K --> Q["Optional transfer utilities<br/>or ensemble experiment"]
```

### Training setup

| Setting | Notebook configuration |
| --- | --- |
| Dataset | CIFAR-10, 10 classes, 32×32 RGB |
| Train / test split | Official 50,000 / 10,000 images; no separate validation set |
| Training augmentation | Random crop (padding 4), horizontal flip, CIFAR-10 AutoAugment |
| Normalization | Mean (0.4914, 0.4822, 0.4465); std (0.2023, 0.1994, 0.2010) |
| Optimizer | AdamW, weight decay 0.05 |
| Loss | Cross-entropy with label smoothing 0.1 |
| Scheduler | Cosine annealing; T_max=10 for trials, T_max=30 for final training |
| Search budget | 3 Optuna trials, up to 15 epochs each, one-hour timeout; patience 3 |
| Final training | 30 epochs |
| Metrics | Macro accuracy, precision, recall and F1 via TorchMetrics; batch-averaged loss |
| Seed | PyTorch and NumPy: 42 |
| Recorded environment | Modal, NVIDIA L4 (24 GB), 4 vCPU, 16 GB RAM (original run documentation) |

### Selected hyperparameters

The search varies CNN backbone, embedding size, attention heads, encoder depth, MLP ratio, dropout, learning rate and batch size. The implementation maps an incompatible sampled head count to a valid divisor of the embedding dimension.

| Parameter | Search space | Selected |
| --- | --- | --- |
| Backbone | EfficientNet-B0 / ResNet-18 | EfficientNet-B0 |
| Embedding dimension | 128, 192, 256, 384 | 128 |
| Heads | 4, 6, 8, 12 (projected if incompatible) | 4 |
| Transformer blocks | 3–6 | 4 |
| MLP ratio | 2.0–4.0 | 2.3883 |
| Dropout | 0.1–0.3 | 0.1828 |
| Learning rate | 1e−4–1e−3, log-scale | 6.487e−4 |
| Batch size | 64, 128, 256 | 256 |

## Results

### Hyperparameter search

| Trial | Backbone | Embedding | Sampled heads | Layers | Best test accuracy |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | EfficientNet-B0 | 128 | 4 | 4 | **85.30%** |
| 1 | EfficientNet-B0 | 256 | 12 | 5 | 84.19% |
| 2 | EfficientNet-B0 | 256 | 6 | 5 | 83.17% |

Trial 0 was selected for the 30-epoch retraining stage. All three recorded trials sampled EfficientNet; the search did not establish a comparison against ResNet-18.

### Final training trace

The values below are transcribed from the executed notebook logs, which print final training metrics every five epochs.

| Epoch | Train accuracy | Test accuracy | Test macro F1 | Test loss |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 74.88% | 82.72% | 0.8249 | 0.9042 |
| 10 | 80.21% | 85.04% | 0.8498 | 0.8447 |
| 15 | 82.89% | 86.46% | 0.8636 | 0.8187 |
| 20 | 84.95% | 87.35% | 0.8731 | 0.7989 |
| 25 | 86.40% | 88.00% | 0.8797 | 0.7965 |
| 30 | 86.96% | 87.85% | 0.8782 | 0.7948 |

![Training and test accuracy from epochs 5 to 30](https://clavinorach.vercel.app/case-studies/cnn-vit-training.webp)

*Accuracy chart reconstructed from the six logged epochs for the author's [portfolio case study](https://clavinorach.vercel.app/projects/hybrid-cnn-vit-image-classification); the underlying notebook log values appear in the table above.*

Best observed accuracy was **88.01%** during retraining; the original 90% target was not met. The best state dictionary and full final-epoch checkpoint need not contain identical model weights. Loss and accuracy traces are available as text logs; no verified confusion-matrix or learning-curve image is bundled.

### What this experiment establishes

It demonstrates a working notebook pipeline for multi-scale CNN feature fusion, transformer classification, automatic hyperparameter search and checkpoint export. The recorded run shows rising test accuracy and falling test loss over the final training schedule.

It does **not** establish an unbiased generalization result, statistically significant gains over conventional CNNs, or a successful ensemble result. The optional ensemble cell ends with an error because no usable members were loaded. A validation split, untouched test set, repeated seeds and matched CNN/ViT baselines would be needed to support stronger comparative claims.

## Reproduce locally

The notebook requires a Python environment with Jupyter, PyTorch, torchvision, Optuna, timm, torchmetrics and NumPy. Install the PyTorch build appropriate to your CPU or CUDA version; then add the notebook dependencies:

```bash
pip install jupyter numpy optuna timm torchmetrics
jupyter lab
```

1. Clone the repository and open [hybrid-cnn-vit.ipynb](hybrid-cnn-vit.ipynb).
2. Adjust the first installation cell if your environment does not use the notebook's `%uv` magic.
3. Set `MODEL_DIR` to a writable directory (the notebook defaults to `/mnt/vit-hybrid-optuna`, intended for a Modal volume).
4. Run the main training cells. CIFAR-10 and pretrained backbone weights are downloaded if absent. CUDA is selected when available, otherwise CPU.
5. Review the optional ensemble separately; it is not a passing reproduction stage in the saved output.

The notebook seeds PyTorch and NumPy, but the Optuna sampler is not explicitly seeded and exact deterministic GPU execution is not configured. Results may vary across runs and dependency versions.

## Repository contents

| File | Purpose |
| --- | --- |
| [hybrid-cnn-vit.ipynb](hybrid-cnn-vit.ipynb) | Architecture, data pipeline, tuning, training, logs and optional experiments |
| [vit-hybrid-optuna/optuna_best.json](vit-hybrid-optuna/optuna_best.json) | Recorded optimization result |
| `vit-hybrid-optuna/best_hybrid_cnn_vit.pth` | Best selected model state dictionary |
| `vit-hybrid-optuna/hybrid_cnn_vit_full.pth` | Final-epoch weights, hyperparameters and training metadata |

Transfer-learning utilities can adapt the classifier to a different class count and optionally freeze the backbone and fusion layer. The notebook defines fine-tuning and checkpoint paths but does not show a completed fine-tuning run on a new dataset.

## Next experiments

- Establish a clean validation/test protocol and repeat the search with multiple seeds.
- Compare against pretrained EfficientNet-B0, ResNet-18 and a ViT-only model under the same split and training budget.
- Ablate multi-scale fusion and preserve a larger spatial token grid; study the accuracy/compute trade-off.
- Evaluate transfer on CIFAR-100 or Tiny-ImageNet, then measure inference latency and model compression.

## Citation & license

If you build upon this implementation, please cite both contributors.

```bibtex
@software{hybrid_cnn_vit_optuna_2025,
  title  = {Hybrid CNN--Vision Transformer for Image Classification},
  author = {Rachmadi, Clavino Ourizqi and Anugerah, Naufal Rahfi},
  year   = {2025},
  url    = {https://github.com/clavinorach/hybrid-cnn-vit}
}
```

Distributed under the [MIT License](LICENSE), copyright 2025 Clavino Ourizqi Rachmadi and Naufal Rahfi Anugerah.

