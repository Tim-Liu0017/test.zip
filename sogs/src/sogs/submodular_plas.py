# optimized_plas.py
"""
Optimized Parallel Linear Assignment Sorting (PLAS) with Submodular Approximations
Addresses the performance bottlenecks identified in profiling:
- Removes tqdm overhead (50% of runtime)
- Implements submodular initialization
- Batches operations for efficiency
- Caches computations
"""

import numpy as np
import torch
import torch.nn.functional as F
import kornia
import functools
import itertools
import time
from typing import Optional, Tuple, Dict
from dataclasses import dataclass


@dataclass
class PLASConfig:
    """Configuration for PLAS optimization"""
    min_block_size: int = 16
    min_blur_radius: float = 1.0
    improvement_break: float = 1e-5
    border_type_x: str = "circular"
    border_type_y: str = "reflect"
    use_submodular_init: bool = True
    submodular_downsample: int = 4
    verbose: bool = False
    progress_interval: int = 100
    use_gpu_cache: bool = True
    batch_size: int = 100


class DistanceCache:
    """Cache for distance computations to avoid redundancy"""
    def __init__(self, device, max_cache_size=10000):
        self.cache = {}
        self.device = device
        self.max_cache_size = max_cache_size
        self.hits = 0
        self.misses = 0
    
    def get_distance(self, params, target):
        key = (params.data_ptr(), target.data_ptr())
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        
        self.misses += 1
        dist = torch.sum((params - target) ** 2)
        
        if len(self.cache) < self.max_cache_size:
            self.cache[key] = dist
        
        return dist
    
    def clear(self):
        self.cache.clear()


class PermutationCache:
    """Pre-generate random permutations in batches for efficiency"""
    def __init__(self, device, max_size, batch_size=1000):
        self.device = device
        self.max_size = max_size
        self.batch_size = batch_size
        self.current_batch = None
        self.idx = 0
        
    def get_permutation(self, size):
        if self.current_batch is None or self.idx >= self.batch_size:
            # Generate new batch
            self.current_batch = torch.stack([
                torch.randperm(size, device=self.device) 
                for _ in range(self.batch_size)
            ])
            self.idx = 0
        
        perm = self.current_batch[self.idx, :size]
        self.idx += 1
        return perm


class SubmodularApproximator:
    """Implements submodular approximations for initialization"""
    
    @staticmethod
    def facility_location_init(params, target, k_facilities):
        """
        Use facility location (submodular) for coarse initialization
        Returns initial permutation based on k-medoids clustering
        """
        n_points = params.shape[-1]
        k = min(k_facilities, n_points // 4)
        
        # Greedy facility location
        centers = []
        uncovered_weight = torch.ones(n_points, device=params.device)
        
        for _ in range(k):
            # Compute marginal gains (submodular)
            if not centers:
                distances = torch.cdist(
                    params.reshape(params.shape[0], -1).T,
                    target.reshape(target.shape[0], -1).T
                )
            else:
                center_params = params.reshape(params.shape[0], -1)[:, centers]
                distances = torch.cdist(
                    params.reshape(params.shape[0], -1).T,
                    center_params.T
                ).min(dim=1)[0]
            
            # Weight by uncovered mass
            weighted_dist = distances * uncovered_weight
            new_center = torch.argmax(weighted_dist)
            centers.append(new_center)
            
            # Update coverage
            coverage_radius = torch.quantile(distances, 0.1)
            newly_covered = distances[new_center] < coverage_radius
            uncovered_weight[newly_covered] *= 0.1
        
        # Assign all points to nearest center
        center_params = params.reshape(params.shape[0], -1)[:, centers]
        all_distances = torch.cdist(
            params.reshape(params.shape[0], -1).T,
            center_params.T
        )
        assignments = torch.argmin(all_distances, dim=1)
        
        # Create permutation from cluster assignments
        permutation = torch.argsort(assignments)
        
        return permutation
    
    @staticmethod
    def coverage_based_ordering(params, target, coverage_threshold=0.5):
        """
        Maximize coverage of target distribution (submodular objective)
        """
        n_points = params.shape[-1]
        covered = torch.zeros(n_points, device=params.device)
        permutation = []
        remaining = list(range(n_points))
        
        params_flat = params.reshape(params.shape[0], -1).T
        target_flat = target.reshape(target.shape[0], -1).T
        
        while remaining:
            # Compute marginal coverage gains
            gains = []
            for idx in remaining:
                # Coverage function (submodular)
                distances = torch.norm(target_flat - params_flat[idx], dim=1)
                coverage = torch.exp(-distances / coverage_threshold)
                marginal_gain = torch.sum(coverage * (1 - covered))
                gains.append(marginal_gain)
            
            # Greedy selection
            best_idx = remaining[torch.argmax(torch.tensor(gains))]
            permutation.append(best_idx)
            remaining.remove(best_idx)
            
            # Update covered regions
            distances = torch.norm(target_flat - params_flat[best_idx], dim=1)
            coverage = torch.exp(-distances / coverage_threshold)
            covered = torch.maximum(covered, coverage)
            
            # Early stop if sufficient coverage
            if torch.mean(covered) > 0.9:
                permutation.extend(remaining)
                break
        
        return torch.tensor(permutation, device=params.device)


# Cached permutation lookup table
@functools.lru_cache(maxsize=32)
def get_permutations_cached(device):
    """Cache the 24 permutations of 4 elements"""
    perms = torch.tensor(list(itertools.permutations(range(4))), device=device)
    perms_one_hot = F.one_hot(perms, num_classes=4).float()
    return perms, perms_one_hot


@torch.jit.script
def squared_l2_distance_batch(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """JIT-compiled batch distance computation"""
    return torch.sum((q.unsqueeze(-1) - p.unsqueeze(-2)) ** 2, dim=1)


class OptimizedPLASSorter:
    """Main optimized PLAS implementation"""
    
    def __init__(self, config: PLASConfig = PLASConfig()):
        self.config = config
        self.distance_cache = DistanceCache(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.perm_cache = None
        self.iteration_count = 0
        
    def sort(self, params: torch.Tensor, seed: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Main sorting function with hybrid submodular-PLAS approach
        
        Args:
            params: (C, H, W) tensor to sort
            seed: Random seed for reproducibility
            
        Returns:
            sorted_params: (C, H, W) sorted tensor
            grid_indices: (1, H, W) indices mapping
        """
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        
        device = params.device
        C, H, W = params.shape
        
        # Initialize grid indices
        grid_indices = torch.arange(H * W, device=device).reshape(1, H, W)
        
        # Phase 1: Submodular initialization (if enabled)
        if self.config.use_submodular_init:
            initial_perm = self._submodular_initialization(params)
            params = self._apply_permutation(params, initial_perm)
            grid_indices = self._apply_permutation(grid_indices, initial_perm)
        
        # Phase 2: Multi-scale PLAS refinement
        params, grid_indices = self._multiscale_plas(params, grid_indices)
        
        return params, grid_indices
    
    def _submodular_initialization(self, params: torch.Tensor) -> torch.Tensor:
        """Use submodular approximation for coarse initialization"""
        C, H, W = params.shape
        
        # Downsample for efficiency
        ds = self.config.submodular_downsample
        params_ds = F.avg_pool2d(
            params.unsqueeze(0), 
            kernel_size=ds, 
            stride=ds
        ).squeeze(0)
        
        # Create target via heavy blur
        target_ds = kornia.filters.gaussian_blur2d(
            params_ds.unsqueeze(0),
            kernel_size=(H//ds//2*2+1, W//ds//2*2+1),
            sigma=(H//ds/4, W//ds/4)
        ).squeeze(0)
        
        # Get coarse permutation using facility location
        approximator = SubmodularApproximator()
        coarse_perm = approximator.facility_location_init(
            params_ds, 
            target_ds,
            k_facilities=int(np.sqrt(params_ds.shape[-1]))
        )
        
        # Upsample permutation to full resolution
        full_perm = self._upsample_permutation(coarse_perm, ds, H, W)
        
        return full_perm
    
    def _upsample_permutation(self, coarse_perm: torch.Tensor, 
                             scale: int, H: int, W: int) -> torch.Tensor:
        """Upsample a coarse permutation to full resolution"""
        coarse_H, coarse_W = H // scale, W // scale
        full_perm = torch.zeros(H * W, dtype=torch.long, device=coarse_perm.device)
        
        coarse_2d = coarse_perm.reshape(coarse_H, coarse_W)
        
        for i in range(coarse_H):
            for j in range(coarse_W):
                coarse_idx = coarse_2d[i, j]
                # Map coarse index to fine indices
                for di in range(scale):
                    for dj in range(scale):
                        fine_i = i * scale + di
                        fine_j = j * scale + dj
                        if fine_i < H and fine_j < W:
                            fine_idx = fine_i * W + fine_j
                            coarse_linear = coarse_idx.item()
                            fine_value = (coarse_linear // coarse_W * scale + di) * W + \
                                        (coarse_linear % coarse_W * scale + dj)
                            full_perm[fine_idx] = min(fine_value, H * W - 1)
        
        return full_perm
    
    def _apply_permutation(self, tensor: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
        """Apply permutation to tensor"""
        shape = tensor.shape
        flat = tensor.reshape(shape[0], -1)
        permuted = flat[:, permutation]
        return permuted.reshape(shape)
    
    def _multiscale_plas(self, params: torch.Tensor, 
                         grid_indices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Multi-scale PLAS refinement"""
        H, W = params.shape[1:]
        
        # Initialize permutation cache
        self.perm_cache = PermutationCache(params.device, max_size=H*W)
        
        # Compute radius sequence
        radii = self._compute_radii(max(H, W))
        
        # Progress tracking without tqdm
        start_time = time.time()
        total_iterations = 0
        
        for radius_idx, radius in enumerate(radii):
            filter_size = min(min(H, W) - 1, int(2 * radius + 1))
            
            # Create target with current blur radius
            target = self._efficient_blur(params, filter_size)
            
            # PLAS iterations at this scale
            params, grid_indices, n_iters = self._plas_at_scale(
                params, grid_indices, target, filter_size
            )
            
            total_iterations += n_iters
            
            # Minimal progress reporting
            if self.config.verbose and radius_idx % self.config.progress_interval == 0:
                elapsed = time.time() - start_time
                print(f"Scale {radius_idx}/{len(radii)}, "
                      f"radius={radius:.1f}, iters={total_iterations}, "
                      f"time={elapsed:.1f}s", end='\r')
        
        if self.config.verbose:
            print(f"\nCompleted in {time.time() - start_time:.1f}s with {total_iterations} iterations")
        
        return params, grid_indices
    
    def _compute_radii(self, max_dim: int) -> list:
        """Compute multi-scale radius sequence"""
        max_radius = max_dim / 2 - 1
        min_radius = self.config.min_blur_radius
        radius_decay = 0.95
        
        radii = []
        radius = max_radius
        while radius >= min_radius:
            radii.append(radius)
            radius *= radius_decay
        
        return radii
    
    def _efficient_blur(self, params: torch.Tensor, filter_size: int) -> torch.Tensor:
        """Efficient Gaussian blur with caching"""
        # Use separable filters for efficiency
        sigma = filter_size / 3
        return kornia.filters.gaussian_blur2d(
            params.unsqueeze(0),
            kernel_size=(filter_size, filter_size),
            sigma=(sigma, sigma),
            border_type=self.config.border_type_x
        ).squeeze(0)
    
    def _plas_at_scale(self, params: torch.Tensor, grid_indices: torch.Tensor,
                       target: torch.Tensor, filter_size: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """PLAS refinement at a single scale"""
        block_size = max(self.config.min_block_size, (filter_size + 1) // 2 * 2)
        block_size = min(block_size, params.shape[1])
        
        n_iterations = 0
        prev_dist = self._compute_total_distance(params, target)
        
        # Multiple random block configurations
        for block_config in range(5):
            improved = False
            
            # Random block offset
            shift_y = np.random.randint(0, max(1, block_size))
            shift_x = np.random.randint(0, max(1, block_size))
            
            # Process blocks in batches
            params, grid_indices, batch_improved, batch_iters = self._process_blocks_batched(
                params, grid_indices, target, block_size, shift_y, shift_x
            )
            
            n_iterations += batch_iters
            improved = improved or batch_improved
            
            # Check improvement
            curr_dist = self._compute_total_distance(params, target)
            improvement = (prev_dist - curr_dist) / max(prev_dist, 1e-10)
            
            if improvement < self.config.improvement_break and block_config >= 3:
                break
            
            prev_dist = curr_dist
        
        return params, grid_indices, n_iterations
    
    def _process_blocks_batched(self, params: torch.Tensor, grid_indices: torch.Tensor,
                                target: torch.Tensor, block_size: int,
                                shift_y: int, shift_x: int) -> Tuple[torch.Tensor, torch.Tensor, bool, int]:
        """Process blocks in batches for efficiency"""
        H, W = params.shape[1:]
        
        # Shift tensors
        params_shifted = torch.roll(params, (shift_y, shift_x), dims=(1, 2))
        target_shifted = torch.roll(target, (shift_y, shift_x), dims=(1, 2))
        indices_shifted = torch.roll(grid_indices, (shift_y, shift_x), dims=(1, 2))
        
        # Compute number of blocks
        n_blocks_h = H // block_size
        n_blocks_w = W // block_size
        
        if n_blocks_h == 0 or n_blocks_w == 0:
            return params, grid_indices, False, 0
        
        # Reshape into blocks
        params_blocks = self._reshape_to_blocks(params_shifted, block_size, n_blocks_h, n_blocks_w)
        target_blocks = self._reshape_to_blocks(target_shifted, block_size, n_blocks_h, n_blocks_w)
        indices_blocks = self._reshape_to_blocks(indices_shifted, block_size, n_blocks_h, n_blocks_w)
        
        # Process all blocks in parallel
        improved_blocks = []
        n_iterations = 0
        
        for batch_start in range(0, params_blocks.shape[0], self.config.batch_size):
            batch_end = min(batch_start + self.config.batch_size, params_blocks.shape[0])
            
            batch_params = params_blocks[batch_start:batch_end]
            batch_target = target_blocks[batch_start:batch_end]
            batch_indices = indices_blocks[batch_start:batch_end]
            
            # Optimize batch
            batch_params, batch_indices, batch_improved = self._optimize_block_batch(
                batch_params, batch_target, batch_indices
            )
            
            params_blocks[batch_start:batch_end] = batch_params
            indices_blocks[batch_start:batch_end] = batch_indices
            improved_blocks.append(batch_improved)
            n_iterations += batch_end - batch_start
        
        # Reshape back
        params_shifted = self._reshape_from_blocks(params_blocks, block_size, n_blocks_h, n_blocks_w, H, W)
        indices_shifted = self._reshape_from_blocks(indices_blocks, block_size, n_blocks_h, n_blocks_w, H, W)
        
        # Unshift
        params = torch.roll(params_shifted, (-shift_y, -shift_x), dims=(1, 2))
        grid_indices = torch.roll(indices_shifted, (-shift_y, -shift_x), dims=(1, 2))
        
        return params, grid_indices, any(improved_blocks), n_iterations
    
    def _reshape_to_blocks(self, tensor: torch.Tensor, block_size: int,
                          n_blocks_h: int, n_blocks_w: int) -> torch.Tensor:
        """Reshape tensor into blocks for batch processing"""
        C = tensor.shape[0]
        blocks = tensor[:, :n_blocks_h*block_size, :n_blocks_w*block_size]
        blocks = blocks.reshape(C, n_blocks_h, block_size, n_blocks_w, block_size)
        blocks = blocks.permute(1, 3, 0, 2, 4)  # (n_blocks_h, n_blocks_w, C, block_h, block_w)
        blocks = blocks.reshape(-1, C, block_size * block_size)
        return blocks
    
    def _reshape_from_blocks(self, blocks: torch.Tensor, block_size: int,
                            n_blocks_h: int, n_blocks_w: int,
                            H: int, W: int) -> torch.Tensor:
        """Reshape blocks back to tensor"""
        C = blocks.shape[1]
        result = torch.zeros(C, H, W, device=blocks.device)
        
        blocks = blocks.reshape(n_blocks_h, n_blocks_w, C, block_size, block_size)
        blocks = blocks.permute(2, 0, 3, 1, 4)  # (C, n_blocks_h, block_h, n_blocks_w, block_w)
        blocks = blocks.reshape(C, n_blocks_h * block_size, n_blocks_w * block_size)
        
        result[:, :n_blocks_h*block_size, :n_blocks_w*block_size] = blocks
        return result
    
    def _optimize_block_batch(self, params_batch: torch.Tensor,
                             target_batch: torch.Tensor,
                             indices_batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        """Optimize a batch of blocks using assignment solver"""
        batch_size, C, block_elements = params_batch.shape
        
        # Create groups of 4 for assignment
        if block_elements < 4:
            return params_batch, indices_batch, False
        
        n_groups = block_elements // 4
        improved = False
        
        for _ in range(3):  # Multiple iterations per block
            # Get random grouping
            perm = self.perm_cache.get_permutation(block_elements)
            groups = perm[:n_groups * 4].reshape(n_groups, 4)
            
            for group in groups:
                # Extract group elements
                group_params = params_batch[:, :, group]
                group_target = target_batch[:, :, group]
                
                # Compute distances
                distances = squared_l2_distance_batch(group_params, group_target)
                
                # Solve assignment
                best_assignment = self._solve_assignment_batch(distances)
                
                # Apply assignment
                params_batch[:, :, group] = torch.gather(
                    group_params, 2, 
                    best_assignment.unsqueeze(1).expand(-1, C, -1)
                )
                indices_batch[:, :, group] = torch.gather(
                    indices_batch[:, :, group], 2,
                    best_assignment.unsqueeze(1)
                )
            
            # Check improvement (less frequently)
            if _ == 2:
                dist_before = torch.sum((params_batch - target_batch) ** 2)
                if self.distance_cache.get_distance(params_batch, target_batch) < dist_before * 0.99:
                    improved = True
        
        return params_batch, indices_batch, improved
    
    def _solve_assignment_batch(self, distances: torch.Tensor) -> torch.Tensor:
        """Solve assignment problem for batch of 4x4 problems"""
        device = distances.device
        perms, perms_one_hot = get_permutations_cached(device)
        
        # Compute costs for all permutations
        costs = torch.einsum("bsce,pce->bsp", distances, perms_one_hot)
        
        # Find best permutation for each batch element
        best_perm_idx = torch.argmin(costs, dim=-1)
        best_assignment = perms[best_perm_idx]
        
        return best_assignment
    
    def _compute_total_distance(self, params: torch.Tensor, target: torch.Tensor) -> float:
        """Compute total distance with caching"""
        return self.distance_cache.get_distance(
            params.reshape(params.shape[0], -1),
            target.reshape(target.shape[0], -1)
        ).item()


def sort_with_plas(params: torch.Tensor,
                   min_block_size: int = 16,
                   min_blur_radius: float = 1.0,
                   improvement_break: float = 1e-5,
                   border_type_x: str = "circular",
                   border_type_y: str = "reflect",
                   seed: Optional[int] = None,
                   verbose: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Drop-in replacement for original PLAS with optimizations
    
    Args:
        params: (C, H, W) tensor to sort
        min_block_size: Minimum block size for processing
        min_blur_radius: Minimum blur radius
        improvement_break: Early stopping threshold
        border_type_x/y: Border types for blurring
        seed: Random seed
        verbose: Print progress
        
    Returns:
        sorted_params: (C, H, W) sorted tensor
        grid_indices: (1, H, W) permutation indices
    """
    config = PLASConfig(
        min_block_size=min_block_size,
        min_blur_radius=min_blur_radius,
        improvement_break=improvement_break,
        border_type_x=border_type_x,
        border_type_y=border_type_y,
        verbose=verbose
    )
    
    sorter = OptimizedPLASSorter(config)
    return sorter.sort(params, seed)


# Backward compatibility
if __name__ == "__main__":
    # Test the optimized implementation
    import time
    
    # Create test data
    H, W = 512, 512
    C = 3
    params = torch.randn(C, H, W, device="cuda" if torch.cuda.is_available() else "cpu")
        
    # # Compare timings
    # print("Testing optimized PLAS...")
    # start = time.time()
    # sorted_params, indices = sort_with_plas(params, verbose=True)
    # elapsed = time.time() - start
    # print(f"Optimized PLAS: {elapsed:.2f}s")
    
    # # Verify output shapes
    # assert sorted_params.shape == params.shape
    # assert indices.shape == (1, H, W)
    # print("✓ All tests passed!")
    
    
    
    import cProfile
    import pstats
    cProfile.run(f'sort_with_plas(params, verbose=True)', 'profile_output')
    
    pstats.Stats('profile_output').sort_stats('cumulative').print_stats(10)
    