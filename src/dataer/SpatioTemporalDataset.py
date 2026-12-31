import torch
import numpy as np
from torch.utils.data import Dataset  # PyG>=2.x 的 Dataset 要求实现抽象方法 len/get，这里改用 torch 原生 Dataset，PyG DataLoader 照常拼 batch
from torch_geometric.data import Data


class SpatioTemporalDataset(Dataset):
    """mask: 可选 [T, N] 损失掩码（少样本协议），返回时放在 Data.m 里，形状 [N]。"""
    def __init__(self, inputs, split, x='', y='', edge_index='', mode='default', mask=None):
        if mode == 'default':
            self.x = inputs[split+'_x'] # [T, Len, N]
            self.y = inputs[split+'_y'] # [T, Len, N]
            if mask is None and isinstance(inputs, dict):
                mask = inputs.get(split+'_mask')
        else:
            self.x = x
            self.y = y
        self.mask = mask
    
    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, index):
        x = torch.Tensor(self.x[index].T)
        y = torch.Tensor(self.y[index].T)
        if self.mask is None:
            return Data(x=x, y=y)  # Returns a Data object containing input features and targets, note that [batch, Node, Step] is converted to -> [batch * Node, Step]
        return Data(x=x, y=y, m=torch.Tensor(self.mask[index]))
    
class continue_learning_Dataset(Dataset):
    def __init__(self, inputs):
        self.x = inputs # [T, Len, N]
    
    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, index):
        x = torch.Tensor(self.x[index].T)
        return Data(x=x)
