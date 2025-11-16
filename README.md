# Complex GAN on Fashion-MNIST Dataset

This project demonstrates the process of building, training, and visualizing a Conditional GAN (Complex GAN) on the Fashion-MNIST dataset using TensorFlow/Keras. The GAN consists of a **Generator** and a **Discriminator**, trained together to generate realistic fashion images conditioned on labels.

---

## Table of Contents
- [Dataset](#dataset)
- [Environment Setup](#environment-setup)
- [Preprocessing](#preprocessing)
- [Data Augmentation](#data-augmentation)
- [Data Generator](#data-generator)
- [Model Architecture](#model-architecture)
- [Training](#training)
- [Visualization](#visualization)
- [Saving and Loading Models](#saving-and-loading-models)
- [Results](#results)

---

## Dataset

The Fashion-MNIST dataset contains 70,000 grayscale images of size 28x28 pixels across 10 classes, including clothing items like T-shirts, trousers, and dresses. The dataset is downloaded using KaggleHub.

### Preview Images

A sample of images from the dataset is visualized to understand the data distribution.

![](img/img.png)
![](img/img_1.png)
![](img/img_2.png)
![](img/img_3.png)

---

## Environment Setup

The project uses Python with the following main libraries: TensorFlow, Keras, OpenCV, Matplotlib, Seaborn, Pandas, and KaggleHub. The environment should be set up to support GPU acceleration if available for faster training.

---

## Preprocessing

Images are reshaped to include the channel dimension and normalized to the range [0,1]. The dataset is shuffled and split into training and validation sets.

---

## Data Augmentation

A custom augmentation pipeline is applied to increase the diversity of training images. This includes:

- Random horizontal flips  
- Optional transformations such as rotations, brightness/contrast adjustments, Gaussian noise  

Augmentations are applied on-the-fly during batch generation.

---

## Data Generator

A custom Keras Sequence is implemented to generate batches of images and labels for training. This generator supports shuffling and augmentation and ensures efficient memory usage.

### Preview Augmented Images

![](img/img_4.png)
![](img/img_5.png)
![](img/img_6.png)
![](img/img_7.png)

---

## Model Architecture

The project implements a **Conditional GAN** with the following components:

- **Generator:** Accepts noise vectors and labels, applies fully connected layers followed by transposed convolutions, and outputs 28x28 grayscale images.
- **Discriminator:** Accepts real or generated images with labels and outputs a probability of authenticity. Includes convolutional layers with dropout for stability.
- **Embedding Layers:** Both generator and discriminator embed class labels to condition image generation.

Model summaries are visualized and saved.

![](cache_models/complex_gan_v1_descrim_arch.png)
![](cache_models/complex_gan_v1_gen_arch.png)

---

## Training

- Models are trained in epochs with the custom data generator.  
- Losses for the generator and discriminator are tracked and saved after each epoch.  
- Generated images are visualized at checkpoints during training to monitor progress.

---

## Visualization

- Generator outputs are visualized in a grid, showing one row per class.  
- Loss curves for generator and discriminator are plotted after training.

![](img.png)

---

## Saving and Loading Models

- Generator and discriminator weights are saved to disk after training.  
- Training history is saved as a pickle file.  
- Models can be reloaded to resume training or generate images without retraining.

---

## Results

- The final model generates fashion images conditioned on class labels.  
- Loss curves and generated images illustrate the training performance.

![](img_1.png)
