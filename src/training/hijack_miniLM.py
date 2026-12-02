"""
MiniLM path for HIJACK. 

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

#Copied from hijack.py
class MLPAdapter(nn.Module) :  
    #MLP Adapter Network 
    def __init__(self, dim = 384) :  
        super().__init__()
        self.network = nn.Sequential( 
            nn.Linear(dim,dim), 
            nn.GELU(), 
            nn.Linear(dim,dim)
        ) 
    def forward(self, token_ids, attention_mask = None) :
        out = self.network(token_ids)
        return out

class ConvAdapter(nn.Module) :
    #depthwise conv so each channel sees its neighbors without adding a full model
    def __init__(self, dim = 384, kernel = 9) :
        super().__init__()
        self.depthwise = nn.Conv1d(dim, dim, kernel, padding = kernel // 2, groups = dim)

    def forward(self, residues, attention_mask) :
        #zero pads so they don't leak into real residues
        x = (residues * attention_mask.unsqueeze(-1)).transpose(1, 2)
        return self.depthwise(x).transpose(1, 2)

# Other adapter networks/objectives

def sinusoidal_table(length, dim) :
    positions = torch.arange(length, dtype = torch.float32)[:, None]
    frequencies = 10000.0 ** (-torch.arange(0, dim, 2, dtype = torch.float32) / dim)
    angles = positions * frequencies
    table = torch.empty(length, dim)
    table[:, 0::2] = angles.sin()
    table[:, 1::2] = angles[:, :dim // 2].cos()
    return table


