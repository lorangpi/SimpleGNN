import torch
from torch.nn import Linear, ReLU
from gnn_layer import GCNConvMP,GCNConvMatrix, SAGEConvMP, SAGEConvMatrix

# NOTE: try to use your own implemented layers. For sanity check, you can try torch_geometric layers to check performance
from torch_geometric.nn import SAGEConv, GCNConv



#  implement a GNN 
class GNN(torch.nn.Module):

    def __init__(self, num_features, out_dim, hid_dim, num_layers, layer_type='GCNConv'): 
        """
        Initialize a GNN model. 

        args: 
            num_features: int, the number of input node features 
            output_dim: int, the dimension of node representations
            hid_dim: int, the hidden dimension used in all layers
            num_layers: int, the number of GNN layers
            layer_type: a string from ["GCNConvMP", "GCNConvMatrix", "SAGEConvMP", "SAGEConvMatrix", "SAGEConv", "GCNConv"] 
        """

        super(GNN, self).__init__()
        
        # choose a layer type  
        Layer = globals()[layer_type]

        #  initialize the first connection layer 
        self.conv1 = Layer(num_features, hid_dim)

        #  initialize the `num_layers - 1` gnn layers 
        self.middle_layers = []
        for i in range(num_layers-1):
            self.middle_layers.append(Layer(hid_dim, hid_dim))

        # initialize a linear layer to compute logits and match the output dimension
        self.lin = Linear(hid_dim, out_dim, bias=False)

    def forward(self, x, edge_list):
        """
        Implement the GNN calculation. 

        args: 
            x: a Tensor of shape [n, num_features], node features
            edge_list: a Tensor of shape [2, num_edges], each column is a tuple contains a pair `(sender, receiver)`. Here `sender` and `receiver`
        """

        # apply these layers to compute the output
        # add non-linear layers between gnn layers and before the last linear layer  

        x = self.conv1(x, edge_list).relu()
        for layer in self.middle_layers:
            x = layer(x, edge_list).relu()

        out = self.lin(x)
        return out

