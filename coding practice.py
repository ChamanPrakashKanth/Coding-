import torch

x = torch.tensor(2.0, requires_grad=True)
t = torch.tensor(3.0, requires_grad=True)

T = x**2 * t + 3*t

# First derivative
dT_dx = torch.autograd.grad(
    T, x, create_graph=True
)[0]

# Second derivative
d2T_dx2 = torch.autograd.grad(
    dT_dx, x, create_graph=True
)[0]

print(d2T_dx2)