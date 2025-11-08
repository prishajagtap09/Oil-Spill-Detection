# src/utils.py
import torch
import yaml
import random
import numpy as np
import os

def load_config(path='config.yaml'):
    with open(path) as f:
        return yaml.safe_load(f)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def save_checkpoint(model, optimizer, epoch, path):
    state = {'model_state': model.state_dict(), 'optim_state': optimizer.state_dict(), 'epoch': epoch}
    torch.save(state, path)

def load_checkpoint(path, model, optimizer=None, map_location='cpu'):
    state = torch.load(path, map_location=map_location)
    model.load_state_dict(state['model_state'])
    if optimizer and 'optim_state' in state:
        optimizer.load_state_dict(state['optim_state'])
    return state.get('epoch', None)
