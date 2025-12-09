import os
from pathlib import Path
import numpy as np
from tqdm import tqdm
import cv2
from plyfile import PlyData
import json
import argparse
import zlib
from plyfile import PlyElement, PlyData
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import time
import logging
import torch
import torch.nn.functional as F

import sys
sys.path.append("sogs/src/sogs")

from sogs_compression import log_transform, sort_with_plas, _get_compress_fn, read_ply, _crop_n_splats, _compress_sh0_with_opacity, _compress_16bit, _compress, _compress_quats, _compress_kmeans



def morton_sort_xyz(xyz):
    def part1by2(n):
        n = n.astype(np.uint64)  # Convert to uint64 to handle larger integers
        n &= 0x1fffff  # 21 bits
        n = (n | (n << 32)) & 0x1f00000000ffff
        n = (n | (n << 16)) & 0x1f0000ff0000ff
        n = (n | (n << 8))  & 0x100f00f00f00f00f
        n = (n | (n << 4))  & 0x10c30c30c30c30c3
        n = (n | (n << 2))  & 0x1249249249249249
        return n

    # Normalize xyz to [0, 1]
    xyz_min = np.min(xyz, axis=0)
    xyz_max = np.max(xyz, axis=0)
    norm_xyz = (xyz - xyz_min) / (xyz_max - xyz_min + 1e-8)
    norm_xyz = np.clip(norm_xyz, 0, 1)
    # Scale to 21 bits
    xyz_int = (norm_xyz * ((1 << 21) - 1)).astype(np.uint32)
    morton_codes = part1by2(xyz_int[:, 0]) | (part1by2(xyz_int[:, 1]) << 1) | (part1by2(xyz_int[:, 2]) << 2)
    index = np.argsort(morton_codes)
    return index



def _get_compress_fn(param_name: str):
    compress_fn_map = {
        "means": _compress_16bit,
        "scales": _compress,
        "quats": _compress_quats,
        "opacities": _compress,
        "sh0": _compress,  # placeholder, actual handling in run_compression
        "shN": _compress_kmeans,
    }
    return compress_fn_map[param_name]


def sort_ply_using_sogs(splats, min_block_size=16, min_blur_radius=16, improvement_break=2, verbose=False):
    n_gs = splats['means'].shape[0]
    n_sidelen = int(n_gs**0.5)
    sort_keys = [k for k in splats if k != "shN"]
    params_to_sort = torch.cat([splats[k].reshape(n_gs, -1) for k in sort_keys], dim=-1)
    torch.manual_seed(0)
    shuffled_indices = torch.randperm(
        params_to_sort.shape[0], device=params_to_sort.device
    )
    params_to_sort = params_to_sort[shuffled_indices]
    grid = params_to_sort.reshape((n_sidelen, n_sidelen, -1))
    _, sorted_indices = sort_with_plas(
        grid.permute(2, 0, 1), min_block_size=min_block_size, min_blur_radius=min_blur_radius, improvement_break=improvement_break, verbose=verbose, seed=0
    )
    sorted_indices = sorted_indices.squeeze().flatten()
    sorted_indices = shuffled_indices[sorted_indices]
    for k in splats:
        splats[k] = splats[k][sorted_indices]
    return splats, sorted_indices

def padding(splats, max_vertex_count):
    if max_vertex_count > splats['means'].shape[0]:
        for k in splats:
            padding_needed = max_vertex_count - splats[k].shape[0]
            if len(splats[k].shape) == 1:
                splats[k] = torch.nn.functional.pad(splats[k], (0, padding_needed), mode='constant', value=0)
            elif len(splats[k].shape) == 2:
                splats[k] = torch.nn.functional.pad(splats[k], (0, 0, 0, padding_needed), mode='constant', value=0)
            elif len(splats[k].shape) == 3:
                splats[k] = torch.nn.functional.pad(splats[k], (0, 0, 0, 0, 0, padding_needed), mode='constant', value=0)
    return splats



def preprocess_ply(splats):
    # Param-specific preprocessing
    splats["means"] = log_transform(splats["means"])
    splats["quats"] = F.normalize(splats["quats"], dim=-1)
    neg_mask = splats["quats"][..., 3] < 0
    splats["quats"][neg_mask] *= -1
    # splats["quats"] = splats["quats"][..., :3]
    splats["sh0"] = splats["sh0"].clamp(-3.0, 3.0)
    if 'shN' in splats:
        splats["shN"] = splats["shN"].clamp(-6.0, 6.0)


def pad_and_crop(splats, max_vertex_count):
    splats = padding(splats, max_vertex_count)
    n_gs = splats['means'].shape[0]
    n_sidelen = int(n_gs**0.5)
    n_crop = n_gs - n_sidelen**2
    if n_crop != 0:
        splats = _crop_n_splats(splats, n_crop)
    return splats


def grid_based_alignment(splats1, splats2, grid_size=64):
    """Align two point clouds using spatial grid binning"""
    means1 = splats1['means'].cpu().numpy()
    means2 = splats2['means'].cpu().numpy()
    
    # Find common bounding box
    all_points = np.vstack([means1, means2])
    min_coords = np.min(all_points, axis=0)
    max_coords = np.max(all_points, axis=0)
    
    # Create grid
    grid_spacing = (max_coords - min_coords) / grid_size
    
    def assign_to_grid(points):
        grid_coords = np.floor((points - min_coords) / grid_spacing).astype(int)
        # Clamp to grid bounds
        grid_coords = np.clip(grid_coords, 0, grid_size - 1)
        # Convert to linear indices
        linear_indices = (grid_coords[:, 0] * grid_size * grid_size + 
                         grid_coords[:, 1] * grid_size + 
                         grid_coords[:, 2])
        return linear_indices
    
    grid_indices1 = assign_to_grid(means1)
    grid_indices2 = assign_to_grid(means2)
    
    # Sort by grid indices
    sort_order1 = np.argsort(grid_indices1)
    sort_order2 = np.argsort(grid_indices2)
    
    return sort_order1, sort_order2





def compute_similarity_metrics(splats1, splats2, n_samples=1000):
    """Compute various similarity metrics between two point clouds"""
    means1 = splats1['means'][:n_samples].cpu().numpy()
    means2 = splats2['means'][:n_samples].cpu().numpy()
    
    # Position similarity (mean L2 distance)
    pos_diff = np.mean(np.linalg.norm(means1 - means2, axis=1))
    
    # Centroid difference
    centroid1 = np.mean(means1, axis=0)
    centroid2 = np.mean(means2, axis=0)
    centroid_diff = np.linalg.norm(centroid1 - centroid2)
    
    # Variance in each dimension
    var1 = np.var(means1, axis=0)
    var2 = np.var(means2, axis=0)
    var_diff = np.mean(np.abs(var1 - var2))
    
    return {
        'mean_l2_distance': pos_diff,
        'centroid_difference': centroid_diff,
        'variance_difference': var_diff
    }




def save_splats_to_image(splats, output_path):
    os.makedirs(output_path, exist_ok=True)
    n_sidelen = int(len(splats['means'])**0.5)
    meta = {}
    verbose = True

    for param_name in splats.keys():
        if param_name == "shN":
            continue
        else:
            compress_fn = _get_compress_fn(param_name)
            meta[param_name] = compress_fn(
                output_path, param_name, splats[param_name], n_sidelen=n_sidelen, verbose=verbose
            )

    with open(os.path.join(output_path, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def process_single_frame(args):
    """Process a single frame - designed for multithreading"""
    i, ply_path, max_vertex_count, sogs_idx, key_splats, output_dir = args
    
    try:
        # Load current frame
        splats_orig = read_ply(ply_path)
        preprocess_ply(splats_orig)
        splats = {k: v.clone() for k, v in splats_orig.items()}
        splats = pad_and_crop(splats, max_vertex_count)
        
        # For other frames, align with key frame
        grid_idx_current, grid_idx_key_aligned = grid_based_alignment(splats, key_splats, grid_size=32)
        splats_grid = {k: v[grid_idx_current] for k, v in splats.items()}
        
        # Apply Morton sorting with the current frame's spatial structure
        xyz_indices_current = morton_sort_xyz(splats_grid['means'].cpu().numpy())
        splats_final = {k: v[xyz_indices_current] for k, v in splats_grid.items()}
        
        # Apply the SOGS sorting index from key frame
        splats_sogs = {k: v[sogs_idx] for k, v in splats_final.items()}
        
        # Save processed frame
        frame_output_dir = os.path.join(output_dir, f'frame_{i:05d}')
        save_splats_to_image(splats_sogs, frame_output_dir)

        return True, f"Frame {i} succeeded"

    except Exception as e:
        logging.error(f"Frame {i} failed: {str(e)}")
        return False, f"Frame {i} failed: {str(e)}"


def process_key_frame(args):
    """Process the key frame to obtain SOGS sorting indices"""
    i, ply_path, max_vertex_count, output_dir = args
    
    try:
        # Load key frame
        splats_orig = read_ply(ply_path)
        preprocess_ply(splats_orig)
        splats = {k: v.clone() for k, v in splats_orig.items()}
        splats = pad_and_crop(splats, max_vertex_count)
        
        # Self-alignment
        grid_idx_key, _ = grid_based_alignment(splats, splats, grid_size=32)
        splats_grid = {k: v[grid_idx_key] for k, v in splats.items()}
        
        # Morton sorting
        xyz_indices_key = morton_sort_xyz(splats_grid['means'].cpu().numpy())
        splats_final = {k: v[xyz_indices_key] for k, v in splats_grid.items()}
        
        # Obtain SOGS sorting indices
        splats_sogs, sogs_idx = sort_ply_using_sogs(splats_final, min_blur_radius=1, verbose=False)
        
        # Save processed key frame
        save_splats_to_image(splats_sogs, output_dir)
        
        return splats, sogs_idx
        
    except Exception as e:
        print(f"Key frame {i} failed: {str(e)}")
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--source", type=str)
    parser.add_argument("-o", "--output", type=str)
    parser.add_argument("--frame_start", type=int, default=0)
    parser.add_argument("--frame_end", type=int, default=40)
    parser.add_argument("--group_size", type=int, default=20)
    parser.add_argument("--interval", type=int, default=1)
    parser.add_argument("--sh_degree", type=int, default=0)
    parser.add_argument("--max_sh_degree", type=int, default=3)
    parser.add_argument("--max_vertex_count", type=int)
    parser.add_argument("--max_workers", type=int, default=None, help="Maximum number of worker threads for parallel processing")
    parser.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Logging level")
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(levelname)s - [%(threadName)s] %(message)s',
        handlers=[
            logging.StreamHandler()
        ]
    )

    frame_start_init = args.frame_start
    frame_end_init = args.frame_end
    group_size = args.group_size
    interval = args.interval
    source_path = args.source
    max_vertex_count = args.max_vertex_count
    if not args.output:
        output_folder = os.path.join(source_path, "feature_image")
    else:
        output_folder = args.output
    sh_degree = args.sh_degree
    SH_N = (sh_degree + 1) * (sh_degree + 1)
    sh_number = 3 * (sh_degree + 1) ** 2

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    min_max_json = {}
    viewer_min_max_json = {}
    group_info_json = {}
    
    # Thread-safe locks for shared data structures
    min_max_lock = threading.Lock()
    viewer_lock = threading.Lock()
    
    # Determine optimal number of workers
    if args.max_workers is None:
        max_workers = min(8, (os.cpu_count() or 1))  # Conservative default
    else:
        max_workers = args.max_workers
    
    logging.info(f"Starting preprocessing with {max_workers} workers")
    logging.info(f"Processing frames {frame_start_init} to {frame_end_init} with group size {group_size}")


    total_groups = int((frame_end_init - frame_start_init) / group_size)
    
    # Process groups with progress tracking
    for group in tqdm(range(total_groups), desc="Processing groups"):

        frame_start = group * group_size + frame_start_init
        frame_end = (group + 1) * group_size + frame_start_init

        group_info_json[str(group)] = {}
        group_info_json[str(group)]['frame_index'] = [group * group_size, (group + 1) * group_size - 1]
        group_info_json[str(group)]['name_index'] = [frame_start, frame_end]

        raw_output_path = os.path.join(output_folder, "raw_images")
        os.makedirs(raw_output_path, exist_ok=True)
        
        
        # find optimal sorted indices for the first frame
        key_frame_file = os.path.join(source_path, "ply", "%05d.ply" % (frame_start))
        if not os.path.exists(key_frame_file):
            logging.warning(f"Key frame file {key_frame_file} does not exist, skipping group {group}")
            continue
        key_splats, sogs_idx = process_key_frame(('0', key_frame_file, max_vertex_count, os.path.join(raw_output_path, f'frame_{frame_start:05d}')))

        # Prepare frame processing tasks for parallel execution
        frame_tasks = []
        max_sh_degree = args.max_sh_degree  # Define max_sh_degree variable
        for frame in range(frame_start, frame_end + 1, interval):
            frame_task = (frame, os.path.join(source_path, "ply", "%05d.ply" % (frame)), max_vertex_count, sogs_idx, key_splats, raw_output_path)
            frame_tasks.append(frame_task)
        
        # logging.info(f"Group {group}: Processing {len(frame_tasks)} frames in parallel")
        start_time = time.time()
        
        # Process frames in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_frame = {executor.submit(process_single_frame, task): task[0] for task in frame_tasks}
            
            completed_frames = 0
            failed_frames = 0
            
            for future in as_completed(future_to_frame):
                frame_num = future_to_frame[future]
                success, result = future.result()
                if success and result is not None:                    
                    completed_frames += 1
                else:
                    failed_frames += 1
                    logging.error(f"Failed to process frame {frame_num}")

        group_time = time.time() - start_time
        logging.info(f"Group {group} completed in {group_time:.2f}s: {completed_frames} successful, {failed_frames} failed")
        
        if failed_frames > 0:
            logging.warning(f"Group {group}: {failed_frames} frames failed to process")
        
        
        # create symlink to faeture_image group folder
        group_output_path = os.path.join(output_folder, f'group{group}')
        os.makedirs(group_output_path, exist_ok=True)
        for ind, frame in enumerate(range(frame_start, frame_end, interval)):
            frame_dir = os.path.join(raw_output_path, f'frame_{frame:05d}')
            if not os.path.exists(frame_dir):
                continue
            meta_json = json.load(open(os.path.join(frame_dir, "meta.json"), 'r'))
            for attr_img in os.listdir(frame_dir):
                if not attr_img.endswith('.png'):
                    continue
                attr_name, postfix = attr_img.split('.')
                src = Path(os.path.abspath(os.path.join(raw_output_path, f'frame_{frame:05d}', attr_img)))
                dst = Path(os.path.abspath(os.path.join(group_output_path, f"{attr_name}_{ind}.png")))
                if dst.exists():
                    dst.unlink()
                dst.symlink_to(src)
                group_info_json[str(group)]['meta'] = meta_json
    
    with open(os.path.join(output_folder, "group_info.json"), "w") as f:
        json.dump(group_info_json, f, indent=2)

    
    logging.info("Preprocessing completed successfully!")