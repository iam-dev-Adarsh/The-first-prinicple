# Convolutional Neural Network: Learning Visual Features

**A Convolutional Neural Network (CNN)** is a neural network designed to learn spatial patterns in grid-like data such as images. Convolutional layers detect local features, pooling layers reduce spatial dimensions, and fully connected layers use the extracted features to produce class scores.

The central intuition is:

> Learn small visual patterns first, combine them into richer features, and use those features to classify the image.

This project defines a compact, three-convolution-layer CNN in PyTorch. Its architecture is compatible with single-channel, 28 × 28 images and produces scores for 10 classes. The executable model definition is in [`main.py`](./main.py).

## 1. Architecture at a Glance

```mermaid
flowchart TD
    A["Input image<br/>1 × 28 × 28"] --> B["Conv2d<br/>1 → 32 channels"]
    B --> C["ReLU + MaxPool<br/>32 × 14 × 14"]
    C --> D["Conv2d<br/>32 → 64 channels"]
    D --> E["ReLU + MaxPool<br/>64 × 7 × 7"]
    E --> F["Conv2d<br/>64 → 64 channels"]
    F --> G["ReLU + MaxPool<br/>64 × 3 × 3"]
    G --> H["Flatten<br/>576 features"]
    H --> I["Linear + ReLU<br/>576 → 64"]
    I --> J["Linear<br/>64 → 10 logits"]
```

The architecture uses:

| Stage | Operation | Output for one 28 × 28 image |
|---|---|---:|
| Input | Grayscale image | `1 × 28 × 28` |
| Convolution 1 | `Conv2d(1, 32, 3, padding=1)` + ReLU + max pooling | `32 × 14 × 14` |
| Convolution 2 | `Conv2d(32, 64, 3, padding=1)` + ReLU + max pooling | `64 × 7 × 7` |
| Convolution 3 | `Conv2d(64, 64, 3, padding=1)` + ReLU + max pooling | `64 × 3 × 3` |
| Flatten | Convert feature maps into a vector | `576` features |
| Fully connected 1 | Linear transformation + ReLU | `64` features |
| Fully connected 2 | Linear transformation | `10` class logits |

The first dimension in a batched tensor is the batch size. For example, a batch of 32 images has input shape `(32, 1, 28, 28)` and output shape `(32, 10)`.

## 2. Convolutional Layers

A 2D convolution applies a learnable filter across local image neighborhoods. The filters respond to patterns such as edges, textures, and combinations of lower-level features.

The model uses three convolutional layers:

```python
self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
```

Each convolution uses a `3 × 3` kernel with padding of 1. With the default stride of 1, this padding preserves height and width before pooling. The number of output channels determines how many learned feature maps each layer produces.

## 3. ReLU and Max Pooling

After each convolution, the model applies the Rectified Linear Unit:

\[
\operatorname{ReLU}(z) = \max(0,z)
\]

ReLU adds nonlinearity to the network. A `2 × 2` max-pooling operation with stride 2 then downsamples each feature map by retaining the maximum value in each local region. For this input, the spatial dimensions change as follows:

```text
28 × 28 → 14 × 14 → 7 × 7 → 3 × 3
```

Max pooling reduces computation and retains strong local activations. Because pooling uses integer-sized windows, odd dimensions are rounded down with the default PyTorch settings.

## 4. Flattening and Classification

After the final pooling layer, the feature-map tensor has shape `(batch_size, 64, 3, 3)`. The model flattens each sample:

```python
x = x.view(-1, 64 * 3 * 3)
```

Each sample becomes a vector of `64 × 3 × 3 = 576` features. The fully connected layers map those features to a 64-unit hidden representation and then to 10 output scores:

```python
self.fc1 = nn.Linear(64 * 3 * 3, 64)
self.fc2 = nn.Linear(64, 10)
```

The final values are **logits**, not probabilities. A training or inference pipeline can apply softmax when probabilities are needed. For classification training with `nn.CrossEntropyLoss`, pass the logits directly; that loss combines the required log-softmax and negative log-likelihood operations.

## 5. Parameter Count

The model contains **93,322 trainable parameters**, including weights and biases in its convolutional and fully connected layers.

## 6. What This Example Does and Does Not Do

The script defines the model, creates an instance, and prints its PyTorch architecture. It does **not**:

- Load or preprocess an image dataset
- Train the model or update its parameters
- Calculate loss, predictions, or accuracy
- Save model weights or generate plots

The architecture's dimensions are compatible with common 28 × 28 grayscale classification tasks, but the code does not select or train on any particular dataset.

## In one sentence

**A CNN learns spatial image features with convolution and pooling, then maps the extracted features to class scores.**

## Contact

- GitHub: [@iam-dev-Adarsh](https://github.com/iam-dev-Adarsh)
- Email: [iamvoid03@gmail.com](mailto:iamvoid03@gmail.com)