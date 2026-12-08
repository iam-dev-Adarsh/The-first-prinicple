# CNN Model Construction Results

## 1. What Was Run

Running [`main.py`](./main.py) constructs a PyTorch CNN and prints its module structure. It does not train the network or measure classification performance.

The model summary is:

```text
CNN(
  (conv1): Conv2d(1, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (conv2): Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (conv3): Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (pool): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  (fc1): Linear(in_features=576, out_features=64, bias=True)
  (fc2): Linear(in_features=64, out_features=10, bias=True)
)
```

## 2. Verified Forward-Pass Smoke Test

To check the declared dimensions, a forward pass was run with one random grayscale tensor of shape `(1, 1, 28, 28)`. The test reported:

| Check | Result |
|---|---:|
| Input shape | `(1, 1, 28, 28)` |
| Output shape | `(1, 10)` |
| Trainable parameters | `93,322` |
| Output values finite | `Yes` |

The output shape means that the model returns 10 logits for the single input image. For a batch of `N` images, the expected shape is `(N, 10)`.

## 3. Feature-Map Dimensions

| Operation | Output shape (excluding batch dimension) |
|---|---:|
| Input | `1 × 28 × 28` |
| Conv1 + ReLU + max pool | `32 × 14 × 14` |
| Conv2 + ReLU + max pool | `64 × 7 × 7` |
| Conv3 + ReLU + max pool | `64 × 3 × 3` |
| Flatten | `576` |
| Fully connected + ReLU | `64` |
| Output layer | `10` logits |

Each padded `3 × 3` convolution preserves the current spatial dimensions. The `2 × 2` pooling layers halve them, rounding down when a dimension is odd.

## 4. Interpretation and Limitations

- The smoke test confirms that the forward pass accepts a single-channel 28 × 28 image and returns 10 scores.
- The parameter count describes the architecture; it does not indicate learned performance.
- The input in the smoke test is randomly generated, not a labeled or representative image.
- No loss, accuracy, predictions, or training curves are available because the current script has no dataset or training loop.
- The model's output is logits. It has not applied softmax or selected a class.

## 5. Reproducing the Check

Run the model-construction example from this directory:

```powershell
python .\main.py
```

The smoke-test dimensions can be checked with:

```python
import torch
from main import CNN

model = CNN()
sample = torch.randn(1, 1, 28, 28)
logits = model(sample)

print(logits.shape)  # torch.Size([1, 10])
```