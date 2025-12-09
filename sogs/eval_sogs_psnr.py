import sys
sys.path.append("../evaluate")
import os

from collections import defaultdict

import argparse

import sys, os, math, numpy as np, torch
from PIL import Image
import cv2
import numpy as np
from tqdm import tqdm

import json

from benchmark_utils import calculate_average_psnr, calculate_average_ssim, calculate_average_lpips, calculate_average_dssim, render_multiview_images, get_ply_vertex_count, get_folder_size





ORI_DATA_ROOT = '../../data/'
COMPRESSED_DATA_ROOT = f'output'
SAVE_IMG = False

def evaluate_single_dataset(dataset, category, num_samples=10, sh_degree=0):
    original_dir = os.path.join(ORI_DATA_ROOT, category, dataset, "ply")
    decompressed_dir = os.path.join(COMPRESSED_DATA_ROOT, category, dataset, "decompressed")
    aim_files = os.listdir(decompressed_dir)
    aim_files = sorted(aim_files)
    items = defaultdict(dict)


    output_dir = os.path.join("output", category, dataset, 'benchmark')
    if os.path.exists(os.path.join(output_dir, "metrics.json")):
        items = json.load(open(os.path.join(output_dir, "metrics.json"), 'r'))
        metrics = dict()
        psnr_list = [items[aim]["psnr"] for aim in items ]
        ssim_list = [items[aim]["ssim"] for aim in items ]
        lpips_list = [items[aim]["lpips"] for aim in items ]
        metrics["average_psnr"] = sum(psnr_list) / len(psnr_list) if psnr_list else 0
        metrics["average_ssim"] = sum(ssim_list) / len(ssim_list) if ssim_list else 0
        metrics["average_lpips"] = sum(lpips_list) / len(lpips_list) if lpips_list else 0
        return metrics
    
    for aim in tqdm(aim_files[:num_samples]):
        
        ori_render_out_dir = os.path.join(output_dir, 'ori')
        render_out_dir = os.path.join(output_dir, 'render')
        os.system(f"rm -rf {ori_render_out_dir}")
        os.system(f"rm -rf {render_out_dir}")
        
        os.makedirs(ori_render_out_dir, exist_ok=True)
        os.makedirs(render_out_dir, exist_ok=True)
        
        goal_file = os.path.join(original_dir, aim)
        render_multiview_images(goal_file, os.path.join(output_dir, "ori"), sh_degree=sh_degree)
        
        decompressed_file = os.path.join(decompressed_dir, aim)
        render_multiview_images(decompressed_file, render_out_dir, sh_degree=sh_degree)
        
        metrics = dict()        
        metrics["name"] = aim
        metrics["psnr"] = calculate_average_psnr(os.path.join(output_dir, "ori"), render_out_dir)
        metrics["ssim"] = calculate_average_ssim(os.path.join(output_dir, "ori"), render_out_dir)
        metrics['dssim'] = calculate_average_dssim(os.path.join(output_dir, "ori"), render_out_dir)
        metrics["lpips"] = calculate_average_lpips(os.path.join(output_dir, "ori"), render_out_dir)
        metrics["number_of_primitives"] = get_ply_vertex_count(decompressed_file)
        items[aim] = metrics

    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(items, f, indent=4)

    metrics = dict()
    psnr_list = [items[aim]["psnr"] for aim in items ]
    ssim_list = [items[aim]["ssim"] for aim in items ]
    lpips_list = [items[aim]["lpips"] for aim in items ]
    metrics["average_psnr"] = sum(psnr_list) / len(psnr_list) if psnr_list else 0
    metrics["average_ssim"] = sum(ssim_list) / len(ssim_list) if ssim_list else 0
    metrics["average_lpips"] = sum(lpips_list) / len(lpips_list) if lpips_list else 0
    return metrics
    

def main():
    for category in ['lhm', 'mv-motion']:
        sh_degree = 0 if category == 'lhm' else 3
        all_metrics = dict()
        datasets = os.listdir(os.path.join(COMPRESSED_DATA_ROOT, category))
        for dataset in datasets:
            metrics = evaluate_single_dataset(dataset, category, sh_degree=sh_degree)
            all_metrics[dataset] = metrics

        # Save all metrics for the category
        with open(f"output/{category}_metrics.json", "w") as f:
            json.dump(all_metrics, f, indent=4)


if __name__ == "__main__":
    main()