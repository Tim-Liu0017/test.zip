import time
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

from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import robust_scale
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA


def gpu_chunked_norm(A, B, chunk_size=1000):
    """
    用GPU分块计算A和B中所有点对的欧氏距离，输出形状为(N, M)
    等价于np.linalg.norm(A[:, np.newaxis, :] - B[np.newaxis, :, :], axis=2)
    
    参数:
        A: 形状为(N, D)的点集
        B: 形状为(M, D)的点集
        chunk_size: 分块大小，控制GPU显存占用
    
    返回:
        形状为(N, M)的距离矩阵
    """
    # 将数据转换为PyTorch张量并移至GPU
    A_gpu = torch.tensor(A, device='cuda', dtype=torch.float32)
    B_gpu = torch.tensor(B, device='cuda', dtype=torch.float32)
    
    N, D = A.shape  # N: A中点的数量，D: 维度
    M = B.shape[0]  # M: B中点的数量
    
    # 初始化结果矩阵（存储在GPU上）
    distance_matrix = torch.empty((N, M), device='cuda', dtype=torch.float32)
    
    # 分块计算
    for i in range(0, N, chunk_size):
        # 取A的当前子块（i到i+chunk_size）
        A_chunk = A_gpu[i:i+chunk_size]  # 形状: (chunk_size, D)
        
        for j in range(0, M, chunk_size):
            # 取B的当前子块（j到j+chunk_size）
            B_chunk = B_gpu[j:j+chunk_size]  # 形状: (chunk_size, D)
            
            # 1. 计算子块差值: (chunk_size, chunk_size, D)
            diff = A_chunk[:, None, :] - B_chunk[None, :, :]
            
            # 2. 计算L2范数（欧氏距离），沿最后一个维度（D）压缩
            # 结果形状: (chunk_size, chunk_size)
            dist_chunk = torch.norm(diff, dim=2)
            
            # 3. 将子块结果写入总矩阵
            distance_matrix[i:i+chunk_size, j:j+chunk_size] = dist_chunk
    
    # 将结果从GPU移回CPU，转换为NumPy数组
    return distance_matrix.cpu().numpy()


def sort_splats_with_umap_and_lap(splats: Dict[str, Tensor], verbose: bool = True) -> Dict[str, Tensor]:
    """
    Correctly sorts splats by using UMAP to find the ideal layout and a
    Linear Assignment Problem solver to map it to the grid.
    """
    n_gs = len(splats["means"])
    n_sidelen = int(n_gs**0.5)
    side_len = n_sidelen
    n_gaussians = n_gs
    assert n_sidelen**2 == n_gs, "Must be a perfect square"

    # --- Step 1: Get the high-dimensional data (same as before) ---
    sort_keys = [k for k in splats if k != "shN"]
    params_to_sort = torch.cat([splats[k].reshape(n_gs, -1) for k in sort_keys], dim=-1)
    
    param_weights = {"means": 3.0, "sh0": 2.0, "scales": 1.0, "quats": 0.5, "opacities": 0.5}
    tensors_to_embed = []
    for name, weight in param_weights.items():
        if name in splats:
            tensor_flat = splats[name].view(n_gs, -1).cpu().numpy()
            tensor_scaled = robust_scale(tensor_flat)
            tensors_to_embed.append(tensor_scaled * weight)
    high_dim_data = torch.concat([torch.from_numpy(t) for t in tensors_to_embed], dim=1).float().to(params_to_sort.device)
    high_dim_data = params_to_sort
    
    

    # --- Step 2: Use UMAP to find the ideal continuous 2D layout ---
    if verbose: print("[1/3] Running UMAP to find optimal 2D embedding...")
    st = time.time()
    umap_model = UMAP(n_neighbors=30, min_dist=0.3, device="cuda", backend="pytorch", compile=False) # Using standard umap-learn for clarity
    # The output is a (N, 2) numpy array of (x,y) coordinates
    embedding = umap_model.fit_transform(high_dim_data)
    embedding = embedding.cpu().detach().numpy()
    if verbose: print(f"UMAP done in {time.time()-st:.2f}s")

    # --- 3. OPTIMIZED ASSIGNMENT: Quantize and Resolve ---
    if verbose: print("[3/4] Performing efficient 'Quantize and Resolve' assignment...")
    st = time.time()
 
        # Create the target grid coordinates
    grid_coords = np.indices((side_len, side_len)).reshape(2, -1).T

    # Calculate the cost matrix: pairwise distance between each embedded point and each grid cell
    # cost_matrix[i, j] = distance from embedding of Gaussian i to grid cell j
    # cost_matrix = np.linalg.norm(embedding[:, np.newaxis, :] - grid_coords[np.newaxis, :, :], axis=2)
    cost_matrix = gpu_chunked_norm(embedding, grid_coords, chunk_size=1000)
    
    print("cost_matrix takes time: ", time.time()-st)

    # Solve the assignment problem using the Hungarian algorithm
    # This finds the permutation of grid cells that minimizes the total distance to the embedding
    _, col_indices = linear_sum_assignment(cost_matrix)
    
    # The `col_indices` now represent the optimal mapping. However, we need to invert it
    # to get the order for sorting the original splats.
    permutation_indices = np.argsort(col_indices)
    if verbose: print(f"Assignment done in {time.time()-st:.2f}s")
    
    # --- Step 4: Apply the final permutation to the original splats ---
    if verbose: print("[3/3] Applying final permutation...")
    perm_tensor = torch.from_numpy(permutation_indices).to(splats["means"].device)
    sorted_splats = {}
    for k, v in splats.items():
        sorted_splats[k] = v[perm_tensor]

    return sorted_splats