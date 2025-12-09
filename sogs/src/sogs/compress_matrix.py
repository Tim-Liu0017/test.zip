import json
import os
from typing import Any, Callable, Dict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchpq.clustering import KMeans
from torch import Tensor
from plas import sort_with_plas

from plyfile import PlyData, PlyElement
from pathlib import Path
from PIL import Image

from torchdr import UMAP
import matplotlib
matplotlib.use('agg') 

torch.set_float32_matmul_precision('high')

from umap_plas import sort_splats_with_umap_and_lap
from sogs_compression import _compress_16bit, _get_compress_fn, sort_splats, _compress_16bit, sort_with_plas, _compress


def _crop_n_splats(matrix, n_crop: int) -> Dict[str, Tensor]:
    matrix_cropped = matrix[:-n_crop]
    return matrix_cropped

def run_compression(compress_dir: str, matrix, improvement_break, verbose: bool) -> None:
    """Run compression

    Args:
        compress_dir (str): directory to save compressed files
        matrix (Tensor): Gaussian splats to compress
    """

    # Pad the feature dimension to be a multiple of 3
    # feature_dim = matrix.shape[1]
    # if feature_dim % 3 != 0:
    #     padding_size = 3 - (feature_dim % 3)
    #     matrix = F.pad(matrix, (0, padding_size), "constant", 0)
    #     print(f"Padded feature dimension from {feature_dim} to {matrix.shape[1]}")
    
    # Pad the number of rows to make the total number of elements a perfect square
    n_gs = matrix.shape[0]
    n_sidelen = int(n_gs**0.5)
    if n_sidelen * n_sidelen < n_gs:
        n_sidelen += 1
    
    n_pad = n_sidelen**2 - n_gs
    if n_pad > 0:
        padding_rows = torch.zeros(n_pad, matrix.shape[1], device=matrix.device)
        matrix = torch.cat([matrix, padding_rows], dim=0)
        print(f"Padded {n_pad} rows to make the matrix square.")

    meta: Dict[str, Any] = {}

    shuffled_indices = torch.randperm(
        matrix.shape[0], device=matrix.device
    )
    params_to_sort = matrix[shuffled_indices]
    grid = params_to_sort.reshape((n_sidelen, n_sidelen, -1))
    
    _, sorted_indices = sort_with_plas(
        grid.permute(2, 0, 1), improvement_break=improvement_break, verbose=verbose
    )
    sorted_indices = sorted_indices.squeeze().flatten()
    sorted_indices = shuffled_indices[sorted_indices]
    sorted_matrix = matrix[sorted_indices].reshape(n_sidelen, n_sidelen, -1)
    reverse_indices = torch.argsort(sorted_indices)

    for i in range(matrix.shape[1]):
        # Save each dimension as a single-channel image
        channel_matrix = sorted_matrix[:, :, i]
        
        # Normalize to 0-255 for image saving
        channel_matrix_norm = (channel_matrix - channel_matrix.min()) / (channel_matrix.max() - channel_matrix.min()) * 255
        img = Image.fromarray(channel_matrix_norm.cpu().numpy().astype(np.uint8))
        
        # Use a different naming scheme for single-channel images
        image_path = os.path.join(compress_dir, f"channel_{i}.png")
        img.save(image_path)
        
        # You might want to store metadata about the compression, like min/max values for decompression
        meta[i] = {
            "path": image_path,
            "min": channel_matrix.min().item(),
            "max": channel_matrix.max().item()
        }
    
    # Save metadata
    with open(os.path.join(compress_dir, "meta.json"), "w") as f:
        json.dump(meta, f)
    


if __name__ == "__main__":
    torch.random.manual_seed(0)
    
    compress_dir = "../../output/test_compress_matrix"
    model_path = '/mnt/data3/home_dir/liangzhicheng/git/LiveAvatar/pretrained_models/sam2/sam2_hiera_tiny.pt'
    
    # Load the model weights
    state_dict = torch.load(model_path)
    
    # It might be inside a 'model' key
    if 'model' in state_dict:
        state_dict = state_dict['model']

    # Concatenate all weights into a single matrix
    all_weights = []
    for name, param in state_dict.items():
        if isinstance(param, torch.Tensor) and 'weight' in name: # Only compress weight parameters
            all_weights.append(param.flatten())
    
    # Get the original feature dimension from the first parameter
    first_param = next(iter(state_dict.values()))
    feature_dim = first_param.shape[0] if len(first_param.shape) > 0 else 1

    matrix = torch.cat(all_weights).cuda()
    
    # Reshape the matrix
    num_rows = matrix.numel() // feature_dim
    matrix = matrix[:num_rows * feature_dim].reshape(num_rows, feature_dim)
    
    os.makedirs(compress_dir, exist_ok=True)
    run_compression(compress_dir, matrix, improvement_break=1e-4, verbose=True)