import os
import os.path as osp
import time
import shutil
import argparse
import logging

import sys

from compress_image_2_video import encode_attribute_videos


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--source", type=str)
    parser.add_argument("-i", "--input", type=str)
    parser.add_argument("-o", "--output", type=str)
    parser.add_argument("--frame_start", type=int, default=0)
    parser.add_argument("--frame_end", type=int, default=40)
    parser.add_argument("--group_size", type=int, default=20)
    parser.add_argument("--qp", type=int, default=25)
    parser.add_argument("--sh_degree", type=int, default=0)
    parser.add_argument("--skip_sh", action='store_true')
    parser.add_argument("--codec", type=str, default="libx264")
    parser.add_argument("--max_workers", type=int, default=None, help="Maximum number of worker threads for parallel encoding")
    parser.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Logging level")

    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('encode_video.log', mode='w')
        ]
    )
    
    group_size = args.group_size
    init_index = args.frame_start
    group_num = int((args.frame_end - args.frame_start) / group_size)
    source_path = args.source
    sh_degree = args.sh_degree
    sh_N = 3 * (sh_degree + 1) ** 2
    sh_rest = sh_N - 3  # number of SH coefficients excluding DC and the first 3 (l=1) coefficients
    num_attributes = 3 + 3 + 3 + sh_rest + 1 + 3 + 4  # 3 for position, 3 for normal, 3 for f_dc, sh_N for f_rest, 1 for opacity, 3 for scale, 4 for rotation

    if not args.input:
        base_dir = os.path.join(source_path, "feature_image")
    else:
        base_dir = args.input
    
    # os.makedirs(save_dir, exist_ok=True)
    qps = [args.qp]
    
    logging.info(f"Starting video encoding process")
    logging.info(f"Source: {source_path}")
    logging.info(f"Base dir: {base_dir}")
    logging.info(f"Frame range: {args.frame_start} to {args.frame_end}")
    logging.info(f"Group size: {group_size}, Groups: {group_num}")
    logging.info(f"QP: {args.qp}, Codec: {args.codec}")
    
    for qp in qps:
        if not args.output:
            save_dir = os.path.join(source_path, f"feature_video_{args.codec}")
            out_dir = os.path.join(save_dir, "png_all_" + str(qp))
        else:
            out_dir = args.output

        os.makedirs(out_dir, exist_ok=True)
        
        # Collect all ffmpeg tasks to run in parallel
        tasks = []
        task_counter = 0

        for group in range(group_num):

            start_index = 0
            # end_index = (group + 1) * group_size
            group_path = os.path.join(out_dir, "group" + str(group))
            os.makedirs(group_path, exist_ok=True)
            # group_video_path = os.path.join(group_path, "video")
            # os.makedirs(group_video_path, exist_ok=True)
            group_video_path = group_path

            input_group_path = os.path.join(base_dir, "group" + str(group))
            
            attributes = ['means_l', 'means_u', 'opacities', 'quats', 'scales', 'sh0']

            for attr in attributes:
                task_counter += 1
                task_id = f"group{group}_{attr}_task{task_counter}"

                if attr in ['means_l', 'means_u']:
                    cmd = f"ffmpeg -start_number {start_index} -i {input_group_path}/{attr}_%d.png -vframes {group_size} -c:v {args.codec} -qp 0 -pix_fmt yuvj444p {group_video_path}/{attr}.mp4 -y"
                elif attr in ['opacities', 'quats', 'scales', 'sh0'] and qp > 22: 
                    cmd = f"ffmpeg -start_number {start_index} -i {input_group_path}/{attr}_%d.png -vframes {group_size} -c:v {args.codec} -qp 22 -pix_fmt yuvj444p {group_video_path}/{attr}.mp4 -y"
                else:
                    # low precision xyz,f_dc_rest, opacity can be lossy compressed
                    cmd = f"ffmpeg -start_number {start_index} -i {input_group_path}/{attr}_%d.png -vframes {group_size} -c:v {args.codec} -qp {qp} -pix_fmt yuvj444p {group_video_path}/{attr}.mp4 -y"
                
                tasks.append((cmd, task_id))

        # Execute all ffmpeg tasks in parallel
        logging.info(f"Prepared {len(tasks)} encoding tasks")
        start_time = time.time()
        completed, failed = encode_attribute_videos(tasks, max_workers=args.max_workers)
        total_time = time.time() - start_time
        
        logging.info(f"Total encoding time: {total_time:.2f}s")
        logging.info(f"Successfully encoded: {completed}/{len(tasks)} videos")
        
        if failed > 0:
            logging.warning(f"Failed to encode {failed} videos. Check the log for details.")

    logging.info("Encoding process completed successfully")
    print("finish")
