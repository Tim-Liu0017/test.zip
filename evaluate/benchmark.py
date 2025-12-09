import sys
import os

from collections import defaultdict

import argparse

import sys, os, math, numpy as np, torch
from PIL import Image
import cv2
import numpy as np
from tqdm import tqdm
from benchmark_utils import calculate_average_psnr, calculate_average_ssim, calculate_average_lpips, calculate_average_dssim, render_multiview_images, get_ply_vertex_count, get_folder_size




ORI_DATA_ROOT = '../../data/'
COMPRESSED_DATA_ROOT = 'test'

SAVE_IMG = False

def evaluate_single_dataset(category, dataset, qps, sh_degree, method='lib264x'):
    original_dir = os.path.join(ORI_DATA_ROOT, category, dataset, "ply")
    aim_files = os.listdir(original_dir)
    aim_files = sorted(aim_files)
    items = defaultdict(dict)


    output_dir = os.path.join("output", category, dataset, 'benchmark')
    if os.path.exists(os.path.join(output_dir, "metrics.json")):
        return
    
    os.makedirs(output_dir + "/ori", exist_ok=True)

    for aim in tqdm(aim_files[:10]):
        ply_index = int(aim.split(".")[0])
        tmp = os.path.join(os.path.join(COMPRESSED_DATA_ROOT, dataset, f"decompressed_ply_{method}", f"qp_0"), f'{ply_index}.ply')
        if not os.path.exists(tmp):
            continue
        
        goal_file = os.path.join(original_dir, aim)
        render_multiview_images(goal_file, os.path.join(output_dir, "ori"), sh_degree=sh_degree)
        
        
        for qp in qps:
            item = dict()
            
            method_render_out_dir = os.path.join(output_dir, method, f'qp_{qp}')
            os.makedirs(method_render_out_dir, exist_ok=True)

            decompressed_dir = os.path.join(COMPRESSED_DATA_ROOT, dataset, f"decompressed_ply_{method}", f"qp_{qp}")
            os.makedirs(decompressed_dir, exist_ok=True)
            decompressed_file = os.path.join(decompressed_dir, f'{ply_index}.ply')
            
            if not os.path.exists(decompressed_file):
                continue

            render_multiview_images(decompressed_file, method_render_out_dir, sh_degree=sh_degree)
            
            item["name"] = aim
            # item["time_compressed"] = time_compressed
            # item["total_time_compressed"] = total_time_compressed
            # item["time_decompressed"] = decompress
            # item["total_time_decompressed"] = total_time_decompress
            item["psnr"] = calculate_average_psnr(os.path.join(output_dir, "ori"), method_render_out_dir)
            item["ssim"] = calculate_average_ssim(os.path.join(output_dir, "ori"), method_render_out_dir)
            item['dssim'] = calculate_average_dssim(os.path.join(output_dir, "ori"), method_render_out_dir)
            item["lpips"] = calculate_average_lpips(os.path.join(output_dir, "ori"), method_render_out_dir)
            item["number_of_primitives"] = get_ply_vertex_count(decompressed_file)
            items[aim][qp] = item
        
    import json
    with open(f"{output_dir}/items.json", "w") as f:
        json.dump(items, f, indent=4)

    original_size = get_folder_size(original_dir)
    metrics = defaultdict(dict)
    
    for qp in qps:
        item = dict()
        compressed_dir = os.path.join(COMPRESSED_DATA_ROOT, dataset, f"feature_video_{method}", f"qp_{qp}")
        decompressed_dir = os.path.join(COMPRESSED_DATA_ROOT, dataset, f"decompressed_ply_{method}", f"qp_{qp}")
        compressed_size = get_folder_size(compressed_dir)
        original_expanded_sh_size = get_folder_size(original_dir) * 9.5 / 2.7
        item["original_size (Mb)"] = original_size
        item["original_expanded_sh_size (Mb)"] = original_expanded_sh_size
        item["compressed_size (Mb)"] = compressed_size
        item['compression ratio'] = compressed_size / original_size
        item['compression ratio **'] = compressed_size / original_expanded_sh_size
        psnr_list = [items[aim][qp]["psnr"] for aim in items if qp in items[aim]]
        ssim_list = [items[aim][qp]["ssim"] for aim in items if qp in items[aim]]
        lpips_list = [items[aim][qp]["lpips"] for aim in items if qp in items[aim]]
        item["average_psnr"] = sum(psnr_list) / len(psnr_list) if psnr_list else 0
        item["average_ssim"] = sum(ssim_list) / len(ssim_list) if ssim_list else 0
        item["average_lpips"] = sum(lpips_list) / len(lpips_list) if lpips_list else 0
        metrics[method][qp] = item
    
    with open(f"{output_dir}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)


def main():
    codecs = ['libx264']
    category = 'mv-motion'
    datasets = ['p2_guitar', 'p2_feipan']
    sh_degree = 3
    
    # datasets = os.listdir('/mnt/data5/liangzhicheng/git/4D/zip3dv/data/demo')
    # datasets = ['ancient', 'black1', 'blue-girl1', 'blue-girl2', 'blue-suit1', 'dress1', 'dress2', 'dress3', 'Mario', 'nezha', 'yellow-suit']
    # qps = [0, 10, 20, 25, 30, 35, 40, 45, 50]
    qps = [25, 35]
    
    category = 'lhm'
    datasets = ['boxing1']
    sh_degree = 0
    
    for dataset in datasets:
        evaluate_single_dataset(category, dataset, qps, sh_degree, method=codecs[0])


if __name__ == "__main__":
    main()