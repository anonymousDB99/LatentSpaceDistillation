import torch
from torch import acos, pi
import gpytorch
from numpy.linalg import norm

def ntk_relu_unit_sphere(X, Z, depth=1, bias=0.):
    """
    Computes the NTK kernel for ReLU networks.
    
    Args:
        X (Tensor): Input tensor of shape (n, d) or (B, n, d)
        Z (Tensor): Input tensor of shape (m, d) or (B, m, d)
        depth (int): number of layers of the network
        bias (float): bias term (default=0.)
    
    Returns:
        Tensor: The kernel matrix of shape (n, m) or (B, n, m)
    """
    from torch import acos, pi
    eps = 1e-4
    kappa_0 = lambda u: (1 - acos(u) / pi)
    kappa_1 = lambda u: u * kappa_0(u) + ((1 - u.pow(2)).clamp(min=0)).sqrt() / pi

    # If Z is None, set it to X
    Z = Z if Z is not None else X

    # Handle batched and non-batched cases
    if X.dim() == 3:
        # X: (B, n, d), Z: (B, m, d)
        norm_x = X.norm(dim=-1).unsqueeze(-1)  # shape: (B, n, 1)
        norm_z = Z.norm(dim=-1).unsqueeze(-2)   # shape: (B, 1, m)
        S = torch.matmul(X, Z.transpose(-2, -1))  # shape: (B, n, m)
    elif X.dim() == 2:
        # X: (n, d), Z: (m, d)
        norm_x = X.norm(dim=-1).unsqueeze(1)  # shape: (n, 1)
        norm_z = Z.norm(dim=-1).unsqueeze(0)  # shape: (1, m)
        S = X @ Z.t()  # shape: (n, m)
    else:
        raise ValueError("Expected X and Z to be 2D or 3D tensors.")

    N = S + bias**2
    for k in range(1, depth):
        # Compute the cosine similarity in a numerically stable way
        in_ = (S / norm_x / norm_z).clamp(min=-1 + eps, max=1 - eps)
        S = norm_x * norm_z * kappa_1(in_)
        N = N * kappa_0(in_) + S + bias**2
    return N, S

class InfNTK(gpytorch.kernels.Kernel):
    def __init__(self, depth=1, bias=0., **kwargs):
        super(InfNTK, self).__init__(**kwargs)
        self.depth = depth
        self.bias = bias
        print(f"Infinite NTK initialized with depth {depth} and bias {bias}.")

    def forward(self, x1, x2, diag=False, **params):
    # Ensure inputs are at least 2D
        if x1.dim() == 1:
            x1 = x1.unsqueeze(0)
        if x2.dim() == 1:
            x2 = x2.unsqueeze(0)
        
        kernel_matrix, _ = ntk_relu_unit_sphere(x1, x2, self.depth, self.bias)
        
        if diag:
            # If kernel_matrix is batched (i.e. 3D), extract the diagonal along the last two dimensions.
            if kernel_matrix.dim() == 3:
                return kernel_matrix.diagonal(dim1=-2, dim2=-1)
            else:
                return torch.diag(kernel_matrix)
        else:
            return kernel_matrix


class InfNNGP(gpytorch.kernels.Kernel):
    def __init__(self, depth=1, bias=0., **kwargs):
        super(InfNNGP, self).__init__(**kwargs)
        self.depth = depth
        self.bias = bias
        print(f"Infinite NTK initialized with depth {depth} and bias {bias}.")

    def forward(self, x1, x2, diag=False, **params):
    # Ensure inputs are at least 2D
        if x1.dim() == 1:
            x1 = x1.unsqueeze(0)
        if x2.dim() == 1:
            x2 = x2.unsqueeze(0)
        
        _, kernel_matrix = ntk_relu_unit_sphere(x1, x2, self.depth, self.bias)
        
        if diag:
            # If kernel_matrix is batched (i.e. 3D), extract the diagonal along the last two dimensions.
            if kernel_matrix.dim() == 3:
                return kernel_matrix.diagonal(dim1=-2, dim2=-1)
            else:
                return torch.diag(kernel_matrix)
        else:
            return kernel_matrix


def ntk_relu(X, Z, depth=1, bias=0., eps=1e-4):
    # "    Returns the evaluation of nngp and ntk kernels\n",
    # "    for fully connected neural networks\n",
    # "    with ReLU nonlinearity.\n",
    kappa_0 = lambda u: (1-np.arccos(u)/np.pi)
    kappa_1 = lambda u: u*kappa_0(u) + np.sqrt(1-u**2)/np.pi
    Z = Z if Z is not None else X
    norm_x = norm(X, axis=-1).clip(min=eps)
    norm_z = norm(Z, axis=-1).clip(min=eps)
    S = X @ Z.T
    N = S + bias**2
    for k in range(1, depth):
        in_ = (S/norm_x/norm_z).clip(min=-1+eps,max=1-eps)
        S = norm_x*norm_z*kappa_1(in_)
        N = N * kappa_0(in_) + S + bias**2
    return N