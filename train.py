import numpy as np
import torch
from torch_geometric.transforms import RandomLinkSplit

def validate(model, data, valid_mask):
    """
    Validate the model by checking its accuracy on the validation set of nodes
    args:
        model: a GNN object 
        data: an object of CoraCS150. data.x contains node features, data.edge_index is the edge list, and data.y contains node labels.   
        valid_mask: nodes used for model validation 
    """

    # set the model to the evaluation mode 
    model.eval()

    # compute the prediction and then the accuracy
    pred = model(data.x, data.edge_index).argmax(dim=1)
    correct = (pred[data.val_mask] == data.y[data.val_mask]).sum()
    acc = int(correct) / int(data.val_mask.sum())

    return acc


def train_epoch(model, data, criterion, optimizer, train_mask):
    """
    A single training epoch. 
    
    args:
        model: a GNN object 
        data: an object of CoraCS150. data.x contains node features, data.edge_index is the edge list, and data.y contains node labels.   
        criterion: the function for computing training loss
        optimizer: the optimizer 
        train_mask: nodes used for training
    """

    # set the mode into the training mode 
    model.train()
    # do not forget to zero out gradients 
    optimizer.zero_grad()  

    # compute model output
    out = model(data.x, data.edge_index)

    # compute the loss. Do not forget to use the `train_mask`

    loss = criterion(out[data.train_mask], data.y[data.train_mask]) 

    # backpropagate gradients 
    loss.backward()  
    optimizer.step()  

    return loss


def train(model, data, criterion, optimizer):
    """
    A single training epoch. 
    
    args:
        model: a GNN object 
        data: an object of CoraCS150. data.x contains node features, data.edge_index is the edge list, and data.y contains node labels.   
        criterion: the function for computing training loss
        optimizer: the optimizer 
        train_mask: nodes used for training
    """

    # indices of all training nodes. 
    all_training_index = (data.y != -1)


    # split training nodes into a training set and a validation set

    # set validation ratio
    valid_ratio = 0.1
    transform = RandomLinkSplit(is_undirected=True, num_val=valid_ratio)
    _, val_data, _ = transform(data)

    # compute training and validation masks 
    valid_mask = val_data
    data.train_mask = all_training_index
    train_mask = data.train_mask

    # loop over training epochs
    for epoch in range(100):

        loss = train_epoch(model, data, criterion, optimizer, train_mask)
        print("Epoch: {}, Loss: {}".format(epoch, loss))
    
        if epoch % 10 == 0:
            # After every 10 epoches, print validation performances
            valid_acc = validate(model, data, valid_mask)
            print("Evaluated at Epoch: {}, validation accuracy:\n{}".format(epoch, valid_acc))
       



