# DSAI 490 – Assignment 1: Representation Learning with Autoencoders

## Project Structure

```
files/
├── autoencoder.py
├── vae.py
├── trainer.py
├── losses.py
├── data_loader.py
├── visualization.py
├── denoising.py
├── experiment.ipynb
├── main.py
└── README.md
```

## Setup

```bash
conda create -y -n medmnist311 python=3.11
conda run -n medmnist311 python -m pip install tensorflow matplotlib scikit-learn numpy
```

## Usage

```bash
conda run -n medmnist311 python main.py
```

Or open `experiment.ipynb` in Jupyter / Colab.

## Dataset
Place `medical-mnist.zip` in the project root (already supported by default).

The loader now automatically:
1. Detects `medical-mnist.zip`
2. Extracts it to `./medical-mnist/` (first run only)
3. Finds the class-folder image root
4. Builds train/validation datasets with an 80/20 split

Optional override:

```bash
DATA_PATH=/path/to/medical-mnist python main.py
```

If neither Medical MNIST nor `train.npy`/`test.npy` are found, it falls back to MNIST.
