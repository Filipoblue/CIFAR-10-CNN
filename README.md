# Comparison of CNN, CNN + Aug and Fine-Tuned ResNet18 on CIFAR-10

This project compares a custom CNN (Convolutional Neural Network), the same CNN with data augmentation, and a fine-tuned ResNet18.
The baseline CNN starts to overfit quickly. Adding data augmentation allows the model to train longer without overfitting. ResNet18 serves as a strong comparison and a practical example of Transfer Learning.

## Comparison

| Model | Epochs | Best Val Acc | Test Acc | Test Loss |
| :--- | :---: | :---: | :---: | :---: |
| CNN (baseline) | 15 | `78.92%` | - | - |
| CNN + Aug | 35 | `83.24%` | `82.05%` | `0.5435` |
| Fine-tuned ResNet18 | 15 | `93.10%` | `91.57%` | `0.3048` |

## Model Architectures

* **Custom CNN (~620k parameters):** 3 convolutional blocks (`Conv2d` → `BatchNorm` → `ReLU` → `MaxPool`) followed by a classifier head with `Dropout` and fully connected layers. *(Dopasuj dokładnie do tego, co masz w kodzie!)*
* **ResNet18 (~11.2M parameters):** Pre-trained on ImageNet, adapted for 32×32 inputs by replacing `conv1` (3×3 kernel, stride 1), removing the initial `maxpool`, and replacing the final `fc` layer for 10 classes.

## Design Choices & Trade-offs

1. **Keeping native 32×32 resolution for ResNet18**
   ResNet18 is pre-trained on 224×224 images. To adapt it to CIFAR-10, there were two options: upscale 32×32 images to 224×224 and fine-tune, or modify the input layers (`conv1` and removing `maxpool`) to fit 32×32 images. Both approaches have trade-offs. Upscaling requires ~49× more computation just to process blurred images. Keeping the default resolution and replacing `conv1` drastically reduces computation, at the cost of losing pre-trained weights in that first layer. In this project, the second approach was chosen.

2. **Data augmentation choices**
   `RandomCrop` and `RandomHorizontalFlip` were selected. `RandomCrop` teaches the model that objects don't always have to be centered and can be slightly cut off. `RandomHorizontalFlip` teaches that objects (like cars) can face either direction. `VerticalFlip` was avoided because upside-down objects don't occur naturally in this dataset.

## Graphs and Result Analysis

![Learning Curves](images/learning_curves.png)
![Confusion Matrix](images/confusion_matrix.png)

Key takeaways from the plots:
- Baseline CNN starts overfitting around epoch 6–7.
- CNN + Aug does not overfit across all 35 epochs, though it learns more slowly.
- ResNet18 starts at epoch 0 with higher accuracy than CNN + Aug reaches after 35 epochs.
- ResNet18 struggles most with the `cat` class (74.0% accuracy), frequently misclassifying cats as dogs (167 times, compared to only 45 dogs misclassified as cats). Other notable confusions include `automobile` predicted as `truck` (50) and `bird` confused with `airplane` (39) or `frog` (36).

## Tech Stack
Python · PyTorch · torchvision · matplotlib · scikit-learn · uv

## How to Run

If you don't have `uv`, you can install it [here](https://docs.astral.sh/uv/getting-started/installation/).
Run `uv sync` and then execute all cells in order in `CIFAR.ipynb`.
Feel free to modify or extend the code — if you find something interesting, open an issue and let me know.

## What Could Be Done Next

Adding a learning rate scheduler, such as `CosineAnnealingLR`. This would especially benefit `CNN + Aug`, where learning slows down in later epochs, and could help fine-tune ResNet18 even further.