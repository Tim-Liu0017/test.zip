import os
import os.path as osp
from pathlib import Path
import time

import json
from tqdm import tqdm


def get_folder_size(folder_path):
    """用pathlib计算文件夹总大小（字节）"""
    path = Path(folder_path)
    if not path.is_dir():
        raise ValueError(f"{folder_path} 不是有效的文件夹")
    # 递归遍历所有文件并累加大小
    return sum(file.stat().st_size for file in path.rglob('*') if file.is_file())


def compress_with_sogs(input_ply_path, output_compressed_dir, improvement_break=1e-2):
    command = f"sogs-compress --ply {input_ply_path} --improvement_break {improvement_break} --output-dir {output_compressed_dir}"
    tik = time.time()
    os.system(command)
    tok = time.time()
    
    original_size = os.path.getsize(input_ply_path)
    compressed_size = get_folder_size(output_compressed_dir)
    compress_time = tok - tik
    return original_size, compressed_size, compress_time


def compress_example(source_dir, output_dir, frame_end=-1, improvement_break=1e-4):
    metrics = {}
    print("Compressing PLY files using SOGS...")
    for i in tqdm(os.listdir(source_dir)[:frame_end]):
        input_ply = osp.join(source_dir, i)
        output_compressed_dir = osp.join(output_dir, os.path.basename(i).replace('.ply', ''))
        os.makedirs(output_compressed_dir, exist_ok=True)
        original_size, compressed_size, compress_time = compress_with_sogs(input_ply, output_compressed_dir, improvement_break)
        metrics[os.path.basename(i)] = {
            "original_size": original_size,
            "compressed_size": compressed_size,
            "compression_ratio": original_size / compressed_size,
            "compress_time": compress_time
        }
    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", type=str, default='p2_guitar', help="Path to the input PLY file.")
    parser.add_argument("--sh_degree", type=int, default=3, help="Spherical harmonics degree.")
    args = parser.parse_args()
    
    data_root_dir = "../../data/"
    category = 'mv-motion'
    data_dir = os.path.join(data_root_dir, category)
    dataset = args.dataset
    
    os.chdir("/mnt/data5/liangzhicheng/git/4D/zip3dv/baseline/sogs")
    source_dir = osp.join(data_dir, dataset, "ply")

    output_dir = osp.join("output", category, dataset, "compressed")
    os.makedirs(output_dir, exist_ok=True)
    all_compress_metrics = {}
    # for improvement_break in [1e-2, 1e-3, 1e-4, 1e-5]:
    for improvement_break in [1e-5]:
        print(f"Compression with improvement_break={improvement_break}")
        compress_metrics = compress_example(source_dir, output_dir, frame_end=10, improvement_break=improvement_break)
        all_compress_metrics[improvement_break] = compress_metrics

    with open(osp.join("output", category, dataset, 'full_metrics.json'), 'w') as f:
        json.dump(all_compress_metrics, f, indent=4)

# python compress_sogs.py -d p2_guitar