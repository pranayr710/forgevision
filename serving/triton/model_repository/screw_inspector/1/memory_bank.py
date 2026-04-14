import torch
import numpy as np

class MemoryBank:
    def __init__(self):
        self.bank = None

    def build_coreset(self, features_list, sampling_ratio=0.1):
        all_features = torch.cat(features_list, dim=0)
        B, C, H, W = all_features.shape
        all_features = all_features.permute(0, 2, 3, 1).contiguous().view(-1, C)
        
        if sampling_ratio < 1.0:
            num_samples = int(len(all_features) * sampling_ratio)
            indices = torch.randperm(len(all_features))[:num_samples]
            self.bank = all_features[indices]
        else:
            self.bank = all_features  # Full bank

    def save(self, filepath):
        torch.save(self.bank, filepath)

    def load(self, filepath, device='cpu'):
        self.bank = torch.load(filepath, map_location=device)
