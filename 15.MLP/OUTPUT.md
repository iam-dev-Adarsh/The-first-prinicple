# MLP Training Results

## 1. Experimental Setup

The example trains a PyTorch Multilayer Perceptron on four observations:

- 2 input features
- 2 output classes
- 16 neurons in the first hidden layer
- 8 neurons in the second hidden layer
- ReLU activation
- Cross-entropy loss
- Adam optimizer
- Learning rate: `0.01`
- Training epochs: `50`
- Random seed: `42`

## 2. Training Loss

![MLP training loss](training_loss.png)

### Loss progression

| Epoch | Cross-entropy loss |
|---:|---:|
| 0 | 0.6360 |
| 10 | 0.4457 |
| 20 | 0.2396 |
| 30 | 0.0750 |
| 40 | 0.0178 |
| 49 | 0.0063 |

The loss decreases consistently from `0.6360` at epoch 0 to `0.0063` at the final epoch. This confirms that Adam is updating the network parameters in a direction that improves classification confidence on the training data.

The curve is smooth because the complete four-sample dataset is processed in every update.

## 3. Final Classification

The trained model reports:

```text
Training complete!
Final loss: 0.0063
Accuracy: 100.00%
```

All four observations are classified correctly.

| Observation | Features | True class | Predicted class |
|---|---|---:|---:|
| 1 | `(1, 2)` | 0 | 0 |
| 2 | `(2, 3)` | 0 | 0 |
| 3 | `(5, 6)` | 1 | 1 |
| 4 | `(6, 7)` | 1 | 1 |

The result demonstrates that the network learns a representation that separates the two groups.

## 4. Decision Boundary

![MLP decision boundary](decision_boundary.png)

The boundary figure samples the feature plane and passes each grid point through the trained network. Grid regions are then shaded according to the predicted class.

The lower-left points belong to class 0, while the upper-right points belong to class 1. The model separates the observations because it has learned a nonlinear combination of the two hidden representations.

This decision-boundary view is descriptive rather than exact: it is a sampled visualization with a grid resolution of `300 x 300`.

## 5. Interpretation

- The continuously decreasing loss indicates stable training.
- The final 100% training accuracy shows that the network fits the available examples.
- The four samples are small and highly separable, so this accuracy does not imply generalization performance.
- A real application would require a larger dataset, validation data, and separate test data.
- The hidden layers provide representation capacity beyond a direct linear input-to-output boundary.

## 6. Reproducibility

The project sets:

```python
torch.manual_seed(42)
np.random.seed(42)
```

This helps reproduce the reported initialization and training result. The loss values can vary slightly depending on PyTorch version, operating system, CPU, or GPU implementation.