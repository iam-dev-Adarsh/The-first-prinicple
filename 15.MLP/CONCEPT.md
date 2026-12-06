# Multilayer Perceptron: Learning Nonlinear Patterns

**A Multilayer Perceptron (MLP)** is a feed-forward artificial neural network that learns patterns through connected layers of neurons. It combines linear transformations with nonlinear activation functions, allowing the model to learn decision boundaries that a single linear classifier cannot represent.

The central intuition is:

> Neurons in each layer transform the input representation; stacked layers enable the network to learn increasingly useful features.

This project implements a small binary-classification MLP in PyTorch. It trains a two-layer hidden network on four two-dimensional observations and demonstrates forward propagation, cross-entropy loss, backpropagation, and gradient-based optimization. The executable example is in [`main.py`](./main.py).

## 1. Network Architecture

The implementation uses:

```text
Input features: 2
Hidden layer 1: 16 neurons
Hidden layer 2: 8 neurons
Output logits: 2 classes
```

The PyTorch model is defined as:

```python
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)
```

`Linear` layers apply:

\[
z = xW^T + b
\]

where \(W\) contains the learnable weights and \(b\) contains the learnable biases.

## 2. ReLU Activation

The hidden layers use the Rectified Linear Unit:

\[
\operatorname{ReLU}(z) = \max(0,z)
\]

ReLU introduces nonlinearity while remaining computationally efficient. It allows the network to model nonlinear regions in the input space and helps gradients propagate more effectively than the original sigmoid and tanh activations in many deep-learning tasks.

The output layer does not apply ReLU because it produces two raw class scores, called logits.

## 3. Training Dataset

The training data is:

```text
Feature 1  Feature 2  Class
    1          2         0
    2          3         0
    5          6         1
    6          7         1
```

The data is stored as tensors:

```python
X = torch.tensor(
    [[1, 2], [2, 3], [5, 6], [6, 7]],
    dtype=torch.float32,
)
y = torch.tensor([0, 0, 1, 1], dtype=torch.long)
```

There are:

- 2 input features
- 2 target classes
- 4 labeled observations

Although the dataset is small, it is sufficient to demonstrate the complete PyTorch training workflow.

## 4. Forward Propagation

Forward propagation passes the input through every layer:

```text
Input
  -> Linear(2, 16)
  -> ReLU
  -> Linear(16, 8)
  -> ReLU
  -> Linear(8, 2)
  -> Logits
```

The first hidden layer learns a 16-dimensional representation, the second hidden layer learns an 8-dimensional representation, and the final layer converts that representation into scores for both classes.

## 5. Cross-Entropy Loss

The model uses PyTorch's cross-entropy loss:

```python
criterion = nn.CrossEntropyLoss()
```

For class \(y\), cross-entropy evaluates the model's predicted probability distribution:

\[
L = -\log(p_y)
\]

After training begins, the loss should decrease as the network learns weights that assign greater probability to the correct class.

## 6. Backpropagation and Adam

The training loop performs:

```python
optimizer.zero_grad()
pred = model(X)
loss = criterion(pred, y)
loss.backward()
optimizer.step()
```

The operations represent:

1. `zero_grad`: clear gradients from the previous iteration.
2. `model(X)`: perform forward propagation.
3. `criterion(pred, y)`: calculate the loss.
4. `backward`: compute gradients by backpropagation.
5. `optimizer.step`: update all trainable parameters.

The project uses the Adam optimizer with a learning rate of `0.01`:

```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
```

Adam adapts the update step for every parameter while combining momentum with an estimate of gradient scale.

## 7. Training Schedule

The model trains for 50 epochs:

```python
for epoch in range(50):
```

An epoch means that the model processes the complete training batch once. With only four observations, each update uses the entire dataset.

The implementation reports loss every 10 epochs.

## 8. Determinism

The script sets NumPy and PyTorch seeds:

```python
torch.manual_seed(42)
np.random.seed(42)
```

Seeding makes weight initialization and result interpretation more reproducible. It does not guarantee identical floating-point behavior across every operating system or hardware accelerator.

## 9. Evaluation

After training, the model switches to evaluation mode and calculates logits and predictions:

```python
model.eval()

with torch.no_grad():
    logits = model(X)
    probabilities = torch.softmax(logits, dim=1)
    predictions = probabilities.argmax(dim=1)
```

`argmax(dim=1)` selects the class with the highest output score. The result should be compared with the true labels to measure accuracy.

## In one sentence

**A Multilayer Perceptron combines linear layers with nonlinear activations to learn data patterns through forward propagation and gradient-based backpropagation.**

## Contact

- GitHub: [@iam-dev-Adarsh](https://github.com/iam-dev-Adarsh)
- Email: [iamvoid03@gmail.com](mailto:iamvoid03@gmail.com)