# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with this repository.

## Project Overview

AdaHessian is a second-order optimizer for neural network training that uses Hessian diagonal approximation. It implements an adaptive learning rate based on curvature information, providing advantages over first-order optimizers like SGD and Adam.

**Paper**: [ADAHESSIAN: An Adaptive Second Order Optimizer for Machine Learning](https://arxiv.org/pdf/2006.00719.pdf)

## Repository Structure

```
adahessian/
├── image_classification/     # PyTorch image classification (CIFAR-10)
│   ├── optim_adahessian.py   # Main AdaHessian optimizer for CNNs
│   ├── main.py               # Training script
│   ├── models/               # ResNet models
│   └── config/               # Training configs for different optimizers
├── transformer/              # NLP/Translation tasks (based on fairseq v0.8.0)
│   ├── fairseq/optim/adahessian.py  # AdaHessian for transformers
│   ├── train.py              # Training script
│   └── config/               # Training configs
├── adahessian_tf/            # TensorFlow implementation
├── instruction/              # Prototype with detailed comments
│   └── adahessian.py         # Documented version with spatial averaging
└── requirements.txt          # Core dependencies
```

## Key Implementation Details

### Critical: create_graph=True

When using AdaHessian, `loss.backward(create_graph=True)` is **required** for Hessian computation:

```python
optimizer = Adahessian(model.parameters())
loss = loss_fn(model(input), target)
loss.backward(create_graph=True)  # Required for Hessian backprop
optimizer.step()
```

### Core Algorithm Components

1. **Hutchinson's trace estimator**: Approximates Hessian diagonal using random vectors
2. **Spatial averaging**: Groups parameters for block-diagonal approximation (especially for Conv layers)
3. **Exponential moving average**: Maintains running averages of gradient and Hessian diagonal

### Key Parameters

- `lr`: Learning rate (default: 0.15 for AdaHessian vs 0.1 for SGD, 0.001 for Adam)
- `betas`: Momentum coefficients (default: (0.9, 0.999))
- `eps`: Numerical stability (default: 1e-4)
- `hessian_power`: Power applied to Hessian (default: 1.0, can try 0.5)
- `single_gpu`: Set to False for multi-GPU distributed training

## Development Commands

### Image Classification (CIFAR-10)

```bash
# Setup
cd image_classification
conda env create -f environment.yml
conda activate adahessian

# Training
python main.py --optimizer adahessian --lr 0.15 --depth 20
python main.py --optimizer sgd --lr 0.1
python main.py --optimizer adam --lr 0.001

# Using config scripts
bash config/resnet20_cifar10/adahessian.sh
```

### Transformer (IWSLT'14 Translation)

```bash
# Setup
cd transformer
conda env create -f environment.yml
python setup.py build develop

# Training
bash config/adahessian.sh
bash config/adam.sh
```

## Dependencies

Core: `torch`, `numpy`, `torchvision`, `pytorchcv`

For transformers: fairseq dependencies (see `transformer/environment.yml`)

## Code Conventions

- Optimizer implementations inherit from `torch.optim.optimizer.Optimizer`
- State dictionary stores: `step`, `exp_avg`, `exp_hessian_diag_sq`
- Conv layers use spatial averaging over kernel dimensions (dims 2,3)
- Distributed training uses `torch.distributed.all_reduce` for synchronization
