# MLP - PyTorch Implementation
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

X = torch.tensor([[1, 2], [2, 3], [5, 6], [6, 7]], dtype=torch.float32)
y = torch.tensor([0, 0, 1, 1], dtype=torch.long)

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

model = MLP()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()
loss_history = []

for epoch in range(50):
    optimizer.zero_grad()
    pred = model(X)
    loss = criterion(pred, y)
    loss_history.append(loss.item())
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f'Epoch {epoch}: loss={loss.item():.4f}')

print('Training complete!')
model.eval()
with torch.no_grad():
    logits = model(X)
    probabilities = torch.softmax(logits, dim=1)
    predictions = probabilities.argmax(dim=1)
    print(f'Final loss: {loss_history[-1]:.4f}')
    print(f'Accuracy: {(predictions == y).float().mean().item():.2%}')

# Training loss figure
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(range(50), loss_history, color='#5470c6', linewidth=2)
ax.set_title('MLP Training Loss')
ax.set_xlabel('Epoch')
ax.set_ylabel('Cross-entropy loss')
ax.grid(True, alpha=0.25)
fig.tight_layout()
fig.savefig('training_loss.png', dpi=180, bbox_inches='tight')
plt.close(fig)

# Decision-boundary figure
x_min, x_max = X[:, 0].min().item() - 1, X[:, 0].max().item() + 1
y_min, y_max = X[:, 1].min().item() - 1, X[:, 1].max().item() + 1
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300),
)
grid = torch.tensor(
    np.column_stack([xx.ravel(), yy.ravel()]),
    dtype=torch.float32,
)

with torch.no_grad():
    grid_predictions = model(grid).argmax(dim=1).numpy().reshape(xx.shape)

fig, ax = plt.subplots(figsize=(8, 6))
contour = ax.contourf(xx, yy, grid_predictions, alpha=0.20, cmap='coolwarm')
scatter = ax.scatter(
    X[:, 0].numpy(),
    X[:, 1].numpy(),
    c=y.numpy(),
    cmap='coolwarm',
    edgecolor='black',
    s=90,
)
ax.set_title('MLP Decision Boundary')
ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')
legend_handles = [
    plt.Line2D([0], [0], marker='o', color='w',
               markerfacecolor=plt.cm.coolwarm(0.1),
               markeredgecolor='black', markersize=8, label='Class 0'),
    plt.Line2D([0], [0], marker='o', color='w',
               markerfacecolor=plt.cm.coolwarm(0.9),
               markeredgecolor='black', markersize=8, label='Class 1'),
]
ax.legend(handles=legend_handles, loc='best')
fig.tight_layout()
fig.savefig('decision_boundary.png', dpi=180, bbox_inches='tight')
plt.close(fig)
