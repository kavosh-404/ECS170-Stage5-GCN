'''
GCN Model for Node Classification
Implements a two-layer Graph Convolutional Network (Kipf & Welling, ICLR 2017).
'''

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvLayer(nn.Module):
    """
    A single graph convolutional layer:
        H = A_hat * X * W + b
    where A_hat is the pre-normalized adjacency matrix with self-loops.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(GraphConvLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x  : (N, in_features)
        # adj: (N, N) sparse normalized adjacency
        support = torch.mm(x, self.weight)          # X * W
        output = torch.spmm(adj, support)           # A_hat * (X * W)
        if self.bias is not None:
            return output + self.bias
        return output

    def __repr__(self):
        return (f'GraphConvLayer('
                f'in={self.in_features}, out={self.out_features})')


class GCN(nn.Module):
    """
    Two-layer GCN:
        Z = softmax(A_hat * ReLU(A_hat * X * W1) * W2)

    Parameters
    ----------
    n_features : int   – number of input node features
    n_hidden   : int   – hidden dimension
    n_classes  : int   – number of output classes
    dropout    : float – dropout rate applied between layers
    """

    def __init__(self, n_features: int, n_hidden: int,
                 n_classes: int, dropout: float = 0.5):
        super(GCN, self).__init__()
        self.gc1 = GraphConvLayer(n_features, n_hidden)
        self.gc2 = GraphConvLayer(n_hidden, n_classes)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gc2(x, adj)
        return F.log_softmax(x, dim=1)

    def embed(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Return hidden-layer node embeddings (before final classification)."""
        with torch.no_grad():
            x = F.relu(self.gc1(x, adj))
        return x
