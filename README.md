# Deep Learning Assignment 1

This repository contains the notebooks and supporting code for Assignment 1 in Deep Learning. The work covers analytical differentiation and gradient descent, followed by image classification on CIFAR-100 using a custom convolutional network and transfer learning.

## Assignment overview

### Question 1: Gradient descent

`Q1_Assignment1.ipynb` derives the partial derivatives of a two-variable objective function, implements gradient descent, and compares optimisation trajectories from several starting points. The notebook visualises the paths over the function's contour plot and identifies the best result among the runs.

### Question 2: CIFAR-100 image classification

The classification notebooks train and evaluate five convolutional architectures on the 100 fine-grained classes in CIFAR-100:

| Notebook | Model |
| --- | --- |
| `Q2_custom_cnn.ipynb` | Custom CNN |
| `Q2_resnet_model.ipynb` | ResNet50 |
| `Q2_vgg19_model.ipynb` | VGG19 |
| `Q2_densenet_model.ipynb` | DenseNet121 |
| `Q2_efficientNet_model.ipynb` | EfficientNetB0 |

The custom CNN is built and trained from scratch. The other notebooks use ImageNet-pretrained backbones with selected layers unfrozen for fine-tuning and a task-specific 100-class classifier. The pretrained-model pipelines resize images to 224 x 224; the custom CNN uses the native 32 x 32 CIFAR-100 images. Training notebooks include validation, learning-rate scheduling, early stopping, and evaluation/visualisation code. Several also compute classification reports and confusion matrices.

## Repository contents

| Path | Description |
| --- | --- |
| `Q1_Assignment1.ipynb` | Derivatives, gradient descent, and optimisation visualisation. |
| `Q2_custom_cnn.ipynb` | Custom CNN training, evaluation, and filter visualisation. |
| `Q2_resnet_model.ipynb` | CIFAR-100 transfer learning with ResNet50. |
| `Q2_vgg19_model.ipynb` | CIFAR-100 transfer learning with VGG19. |
| `Q2_densenet_model.ipynb` | CIFAR-100 transfer learning with DenseNet121. |
| `Q2_efficientNet_model.ipynb` | CIFAR-100 transfer learning with EfficientNetB0. |
| `utils.py` | Dataset loading, preprocessing, plotting, and evaluation helpers. |
| `Santhosh_Assignment 1_DML.pdf` | Assignment report included with the submitted work. |

The CIFAR-100 dataset and trained model files are not included. The notebooks save trained models when run.

## Requirements

Use Python 3.9 or newer with Jupyter Notebook or JupyterLab. Install the libraries used by the notebooks:

```bash
python -m pip install jupyter numpy matplotlib sympy scikit-learn tensorflow
```

TensorFlow training performance depends on the available hardware. The transfer-learning notebooks enable mixed precision and GPU memory growth when a compatible GPU is available.

## Dataset

Download the CIFAR-100 Python version and extract it so the directory contains the `train`, `test`, and `meta` files. Set the data directory in each Question 2 notebook to the extracted location. The current notebooks use `/workspace/cifar-100-python` as their default path; change this value to match your environment.

## Running the notebooks

Start Jupyter from the project directory:

```bash
jupyter notebook
```

Run `Q1_Assignment1.ipynb` independently. Before running the Question 2 notebooks, make the helper module and data paths match your local setup. The notebooks import `my_utils`, while the provided helper file is named `utils.py`; either rename `utils.py` to `my_utils.py` or update those imports to `from utils import ...`. Also update the `/workspace` path entries to point to this project's location and the extracted CIFAR-100 directory.

Run the training cells in the selected model notebook from top to bottom. Training can take substantial time, particularly for the 224 x 224 transfer-learning models. The notebooks include code to save trained model files; ensure the save path is writable in your environment.

## Reproducibility

The notebooks set random seeds in selected workflows and use a stratified train/validation split for the transfer-learning experiments. Exact results may vary with TensorFlow, hardware, and runtime versions. Refer to the notebooks and the included report for the recorded implementation and results.
