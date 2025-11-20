import torch
import torch.nn as nn
from torch.nn import Linear, ReLU
from torch_geometric.nn.conv import MessagePassing
from torch.nn import Parameter
from torch import Tensor
from torch_geometric.typing import Adj, SparseTensor, OptPairTensor
from torch_geometric.utils import spmm,to_dense_adj, add_self_loops,  degree
import torch_sparse


# We don't include the final non-linear transformation in the layer implementation 
# to gain some extra flexibility. Instead, we apply the non-linear transformation outsize of the layer.

class GCNConvMP(MessagePassing):
    """
    GCN is from the paper "Semi-Supervised Classification with Graph Convolutional Networks". It is motivated from graph singal processing but 
    can be implemented using a message passing structure. Please check the documentation of [GCNConv](https:* norm.view(-1,1)//pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GCNConv.html#torch_geometric.nn.conv.GCNConv) and implement the layer with the MessagePassing framework.  
    """

    def __init__(self, in_channels: int, out_channels: int, W_init: Tensor = None, b_init: Tensor = None):
        """
        Initialize a linear transformation and the bias term  
        args: 
            in_channels: int, the dimension of the input
            out_channels: int, the dimension of the output
            W_init: Tensor, used to initialize the linear transformation
            b_init: Tensor, used to initialize the bias term 
        """
        
        #  please choose the aggegation function for the layer. You need to check the documentation of MessagePassing
        super().__init__(aggr="add") #"add", "sum" "mean", "min", "max" or "mul"

        # Need to decide hidden dimensions
        #  uncomment the follow two lines 

        self.in_channels = in_channels
        self.out_channels = out_channels

        
        # Initialize a linear layer and the bias term 
        #  uncomment the follow two lines 
        self.lin = Linear(in_channels, out_channels, bias=False)
        self.bias = Parameter(torch.Tensor(out_channels))

        # Provide an interface for unittest
        # If the initialization prameters are not `None`, then use them to initialize model parameters
        #  Uncomment the following code block

        if W_init is not None: 
            with torch.no_grad():
                self.lin.weight.data = W_init.data

        if b_init is not None:
            self.bias = Parameter(b_init)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """
         Implement the forward calculation of the GCNConv 

         args:
             x - Tensor with node features of shape [num_nodes, c_in]
             edge_index - Tensor with (senders, receivers) Shape: [2, num_edges]

         return:
             out  - Tensor with node features of shape [num_nodes, c_out]
        """

        # Linear transformation of the input, which is the `X\Theta` term in the documentation
        #  uncomment this line
        x = self.lin(x)


        # The GCN calculation uses $$\hat{A} = A + I$$ as the adjacency matrix, which is equivalent to add self-loops
        # Please consult the documentation of [`add_self_loops`](https://pytorch-geometric.readthedocs.i>o/en/latest/modules/utils.html#torch_geometric.utils.add_self_loops)
        #  add self-loops to get a new list of edges 
        
        edge_index, _ = add_self_loops(edge_index=edge_index, num_nodes=x.size(0))

        #  compute the degree of the graph   
        # Please check the documentation of [`degree`](https://pytorch-geometric.readthedocs.io/en/latest/modules/utils.html#torch_geometric.utils.degree)
        row, col = edge_index
        deg = degree(row)

        #  compute the square root of the degree
        deg_inv_sqrt = deg.pow_(-0.5)
        
        #  compute the normalization factor for each EDGE 
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        
        # Note that the `propagate` function calls the `message` function, applies the aggregation,  and call the `update` function 
        out = self.propagate(edge_index, x=x, norm=norm)

        #  add the the bias term to the output
        out = out + self.bias

        return out


    def message(self, x_j: Tensor, norm: Tensor) -> Tensor:
        
        # the first argument receives unnamed argument  
        # norm is a named argument passed in by the propagate function

        #  implement this message function
        # x_j has shape [E, out_channels]
        # norm has shape [E]
        # The message should be x_j / norm_j
        # norm_j should be 1/sqrt(d_i * d_j), which should be passed in from the forward function

        msg = norm.view(-1, 1) * x_j

        return msg


    def update(self, x_i: Tensor) -> Tensor:

        # same here: the argument receives unnamed argument  
        
        #  implement this update function 

        x_i_upd = x_i
        return x_i_upd


class SAGEConvMP(MessagePassing):
    """
    This class should implement the same function as SAGEConv using the MessagePassing framework. Please check the documentation of [SAGEConv](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.SAGEConv.html#torch_geometric.nn.conv.SAGEConv). 

    We only consider the case `project=False`

    """

    def __init__(self, in_channels: int, out_channels: int, w1_init: Tensor = None, w2_init: Tensor = None):
        """
        Initialize two linear transformations  
        args: 
            in_channels: int, the dimension of the input
            out_channels: int, the dimension of the output
            w1_init: Tensor, used to initialize the first linear transformation
            w2_init: Tensor, used to initialize the second linear transformation
        """
 
        #  please choose the aggegation function for the layer 
        super().__init__(aggr="mean")

        self.in_channels = in_channels
        self.out_channels = out_channels

        #  please do an initialization similar to that in the GCN layer
        # We will need two linear transformations, and there is not a bias term
    
        self.lin1 = Linear(in_channels, in_channels, bias=False)
        self.lin2 = Linear(in_channels, out_channels, bias=False)

        if w1_init is not None:
            # initalize self.lin1 with the given initializer  
            with torch.no_grad():
                self.lin1.weight.data = w1_init.data

        if w2_init is not None:
            # initalize self.lin2 with the given initializer  
            with torch.no_grad():
                self.lin2.weight.data = w2_init.data


    def forward(self, x: Tensor, edge_index: Adj) -> Tensor:
        """
        This function implements the SAGEConv layer. 
            args:
                x: Tensor with node features of shape [num_nodes, in_channels]
                edge_index: Tensor with (senders, receivers) Shape: [2, num_edges]

            return:
                out: Tensor with node representations of shape [num_nodes, out_channels]
        """
        # the function just calls the `self.propagate`  function

        out = self.propagate(edge_index, x=x)

        return out

    def message(self, x_j: Tensor) -> Tensor:
        
        #  implement this function
        msg = x_j

        return msg 


    def update(self, agg_i: Tensor, x: Tensor) -> Tensor:
        
        # agg_i accepts the output of aggregation as an unnamed var

        #  implement this function
        x_i_upd = self.lin1(x) + self.lin2(agg_i)

        return x_i_upd 


# NOTE: this is a subclass of nn.Module. It is NOT in message-passing framework
class GCNConvMatrix(nn.Module):
    """
    GCN is from the paper "Semi-Supervised Classification with Graph Convolutional Networks". Please check the documentation of [GCNConv](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GCNConv.html#torch_geometric.nn.conv.GCNConv) and implement the layer with matrix operations.  
    """

    def __init__(self, in_channels: int, out_channels: int, W_init: Tensor = None, b_init: Tensor = None):
        """
        Initialize a linear transformation and the bias term  
        args: 
            in_channels: int, the dimension of the input
            out_channels: int, the dimension of the output
            W_init: Tensor, used to initialize the linear transformation
            b_init: Tensor, used to initialize the bias term 
        """
 
        super().__init__()

        ##  initialize a linear transformation and the bias term in a similar way as above 
        self.lin = Linear(in_channels, out_channels, bias=False)
        self.bias = Parameter(torch.Tensor(out_channels))

        if W_init is not None:
            with torch.no_grad():
                self.lin.weight.data = W_init.data

        if b_init is not None:
            self.bias = Parameter(b_init)

        self.in_channels = in_channels
        self.out_channels = out_channels


    def forward(self, x, edge_index):
        """
        Implement the GCNConv using sparse  matrix multiplications 
        args:
            x: Tensor with node features of shape [num_nodes, c_in]
            edge_index: Tensor with (senders, receivers) Shape: [2, num_edges]
        return:
            out: Tensor with node features of shape [num_nodes, c_out]
        """

        #  implement the GCNConv layer using matrix calculation  
        # Please consult this page to see how to use sparse matrices:
        # https://pytorch-geometric.readthedocs.io/en/latest/advanced/sparse_tensor.html

        # You need to convert the edge list to an adjacency matrix first 
        x = self.lin(x)

        edge_index, _ = add_self_loops(edge_index=edge_index, num_nodes=x.size(0))

        adj_t = SparseTensor(row=edge_index[0], col=edge_index[1])

        row, col = edge_index
        deg = degree(row)
        deg_inv_sqrt = deg.pow_(-0.5)
        deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0.)
        adj_t = torch_sparse.mul(adj_t, deg_inv_sqrt.view(-1, 1))
        adj_t = torch_sparse.mul(adj_t, deg_inv_sqrt.view(1, -1))

        out = adj_t.matmul(x)    # Sparse-dense matrix multiplication
        return out


class SAGEConvMatrix(nn.Module):
    """
    This class should implement the same function as SAGEConv using matrix multiplications. Please check the documentation of [SAGEConv](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.SAGEConv.html#torch_geometric.nn.conv.SAGEConv). We only consider the case `project=False`. 

    """


    def __init__(self, in_channels: int, out_channels: int, w1_init: Tensor = None, w2_init: Tensor = None):
        """
        Initialize two linear transformations  
        args: 
            in_channels: int, the dimension of the input
            out_channels: int, the dimension of the output
            w1_init: Tensor, used to initialize the first linear transformation
            w2_init: Tensor, used to initialize the second linear transformation
        """
    

        super().__init__()


        ##  initialize a linear transformation and the bias term in a similar way as above 
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.lin1 = Linear(in_channels, out_channels, bias=False)
        self.lin2 = Linear(in_channels, out_channels, bias=False)

        if w1_init is not None:
            # initalize self.lin1 with the given initializer  
            with torch.no_grad():
                self.lin1.weight.data = w1_init.data

        if w2_init is not None:
            # initalize self.lin2 with the given initializer  
            with torch.no_grad():
                self.lin2.weight.data = w2_init.data


    def forward(self, x, edge_index):
        """
        Implement the SAGEConv function using matrix operations

        args:
            x: Tensor with node features of shape [num_nodes, c_in]
            edge_index - Tensor with (senders, receivers) Shape: [2, num_edges]
        return:
            out: Tensor with node features of shape [num_nodes, c_out]
        """
        #  implement the SAGEConv layer using matrix calculation  
        # Please consult this page to see how to use sparse matrices:
        # https://pytorch-geometric.readthedocs.io/en/latest/advanced/sparse_tensor.html

        # You need to convert the edge list to an adjacency matrix first 
        adj_t = SparseTensor(row=edge_index[0], col=edge_index[1])

        row, col = edge_index
        deg = degree(row)
        deg_inv_sqrt = deg.pow_(-1.)
        deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0.)
        adj_t = torch_sparse.mul(adj_t, deg_inv_sqrt.view(-1, 1))

        out = self.lin1(x) + self.lin2(adj_t.matmul(x))   # Sparse-dense matrix multiplication
        return out


