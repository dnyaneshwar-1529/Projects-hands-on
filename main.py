# This in mini practive project for practicing the Training loop
# 1.Data Input formatting
# 2.Input Tensor
# 3.Forward pass
# 4.Loss
# 5.Backpropagation
# 6.Weight update
# 7.Zero grad

import torch

# -------------------
# Data
# -------------------
x = torch.tensor([[1.0],
                  [2.0],
                  [3.0],
                  [4.0]])

y = torch.tensor([[90.0],
                  [80.0],
                  [70.0],
                  [60.0]])

# -------------------
# Parameters
# -------------------
w = torch.tensor([[1.0]],requires_grad=True)
b = torch.tensor([[0.0]], requires_grad=True)

lr = 0.01

# -------------------
# Training Loop
# -------------------

for epochs in range(50):
    y_Pred =x * w + b

    loss = ((y_Pred - y)**2).mean()

    loss.backward()

    with torch.no_grad():
        w-=lr*w.grad
        b-=lr*b.grad

    w.grad.zero_()
    b.grad.zero_()

    if epochs % 10 == 0:
        print(epochs, loss.item())
        
