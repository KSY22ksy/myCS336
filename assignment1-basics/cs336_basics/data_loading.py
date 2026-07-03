import random 
import torch
import numpy.typing as npt

def data_loading(dataset:npt.NDArray, batch_size:int, context_length:int, device:str):

    inputs_list = []
    targets_list = []

    for _ in range(batch_size):
        start = random.randint(0, len(dataset) - context_length - 1)
        input_seq = dataset[start : start + context_length]
        target_seq = dataset[start + 1 : start + context_length + 1]

        inputs_list.append(input_seq)
        targets_list.append(target_seq)
    
    inputs = torch.tensor(inputs_list, dtype=torch.long)
    targets = torch.tensor(targets_list, dtype=torch.long)
    
    return inputs.to(device), targets.to(device)
