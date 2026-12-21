# Reference environment

[English](../README.md) · [中文](../README.zh-CN.md) · [Reproduction](../docs/reproduction.md) · [Results](../docs/results-map.md) · [Data](../docs/data-availability.md)

The reference training environment used Python 3.13.13, PyTorch 2.11.0 and CUDA 12.8. Its installed-package record is [server-pip-freeze.txt](server-pip-freeze.txt).

CPU scoring, inference tables and plotting use `requirements.txt`. TCN and feature-MLP training require PyTorch; a compatible NVIDIA installation is described by `requirements-gpu-cu128.txt`. The filtered MLP settings use CUDA with bfloat16 automatic mixed precision, 100 epochs and batch size 256. TCN settings and its three seeds are defined in `configs/`.

Software tests can run with a CPU PyTorch build. Training timings and GPU memory use depend on the device and installed libraries.
