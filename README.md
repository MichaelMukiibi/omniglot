# Omniglot Character Classification with PyTorch

Train a Convolutional Neural Network (CNN) to classify handwritten characters from the Omniglot dataset using PyTorch.

## Prerequisites

Ensure you have Python 3 installed alongside the required environment packages.

* Install the required dependencies via pip:
    ```bash
    pip install torch torchvision numpy scikit-learn jupyter
    ```

## Pipeline Workflow

The notebook automatically handles the complete deep learning lifecycle:

* **Dataset Retrieval:** Downloads both background and evaluation splits of the Omniglot dataset using `torchvision.datasets`.
* **Data Augmentation:** Regulates training using runtime operations like random horizontal and vertical flips.
* **Model Architecture:** Builds a custom 2-layer convolutional neural network (CNN) with Max-Pooling and Dense linear layers.
* **Optimization Loop:** Maximizes classification accuracy over 5 epochs using the Adam optimizer and Cross-Entropy loss.
* **Evaluation Metrics:** Extracts per-class classification analytics (Precision, Recall, F1-Score) using `scikit-learn`.

## Training
* Add W&B API key to .env
```bash
WANDB_API_KEY=wandb_
```

* Add API key to .env
```bash
source .env
```

* Run training script on Colab instance
```bash
 colab run --gpu T4 -s omniglot-training train.py --wandb_key $WANDB_API_KEY
 ```

## Notes

* **CUDA Out of Memory:** Lower the `batch_size` parameter in the `DataLoader` initialization from `64` to `32` if your graphics hardware encounters resource constraints.