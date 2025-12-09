import os
import time
import shutil
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import logging

def run_ffmpeg_command(cmd, task_id):
    """Run a single ffmpeg command with error handling and logging"""
    try:
        start_time = time.time()
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True)
        duration = time.time() - start_time
        logging.info(f"Task {task_id} completed in {duration:.2f}s")
        return True, task_id, duration
    except subprocess.CalledProcessError as e:
        logging.error(f"Task {task_id} failed: {e}")
        logging.error(f"Command: {cmd}")
        logging.error(f"Error output: {e.stderr}")
        return False, task_id, 0

def encode_attribute_videos(tasks, max_workers=None):
    """Encode multiple attribute videos in parallel using ThreadPoolExecutor"""
    if max_workers is None:
        max_workers = min(32, (os.cpu_count() or 1) + 4)  # Default to reasonable number of workers
    
    logging.info(f"Starting encoding with {max_workers} workers for {len(tasks)} tasks")
    
    completed_tasks = 0
    failed_tasks = 0
    total_duration = 0
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_task = {executor.submit(run_ffmpeg_command, cmd, task_id): (cmd, task_id) for cmd, task_id in tasks}
        
        # Process completed tasks
        for future in as_completed(future_to_task):
            success, task_id, duration = future.result()
            if success:
                completed_tasks += 1
                total_duration += duration
            else:
                failed_tasks += 1
            
            # Progress reporting
            if (completed_tasks + failed_tasks) % 10 == 0 or (completed_tasks + failed_tasks) == len(tasks):
                logging.info(f"Progress: {completed_tasks + failed_tasks}/{len(tasks)} tasks completed ({completed_tasks} success, {failed_tasks} failed)")
    
    avg_duration = total_duration / completed_tasks if completed_tasks > 0 else 0
    logging.info(f"Encoding completed: {completed_tasks} success, {failed_tasks} failed, avg time per task: {avg_duration:.2f}s")
    
    return completed_tasks, failed_tasks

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

            start_index = group * group_size + init_index
            # end_index = (group + 1) * group_size
            group_path = os.path.join(out_dir, "group" + str(group))
            os.makedirs(group_path, exist_ok=True)
            # group_video_path = os.path.join(group_path, "video")
            # os.makedirs(group_video_path, exist_ok=True)
            group_video_path = group_path

            input_group_path = os.path.join(base_dir, "group" + str(group))

            for i in range(num_attributes + 3):
                if i in [6, 7, 8]:
                    continue  # normal is not stored
                task_counter += 1
                task_id = f"group{group}_attr{i}_task{task_counter}"
                
                if i in [1,3,5]:
                    cmd = f"ffmpeg -start_number {start_index} -i {input_group_path}/%d_{i}.png -vframes {group_size} -c:v {args.codec} -qp 0 -pix_fmt yuvj444p {group_video_path}/{i}.mp4 -y"
                elif i in [9, 10, 11, sh_rest + 13, sh_rest + 14, sh_rest + 15,  sh_rest + 16, sh_rest + 17, sh_rest + 18, sh_rest + 19] and qp > 22: 
                    # f_dc_base, scale and rotation need high precision
                    cmd = f"ffmpeg -start_number {start_index} -i {input_group_path}/%d_{i}.png -vframes {group_size} -c:v {args.codec} -qp {qp} -pix_fmt yuvj444p {group_video_path}/{i}.mp4 -y"
                else:
                    # low precision xyz,f_dc_rest, opacity can be lossy compressed
                    cmd = f"ffmpeg -start_number {start_index} -i {input_group_path}/%d_{i}.png -vframes {group_size} -c:v {args.codec} -qp {qp} -pix_fmt yuvj444p {group_video_path}/{i}.mp4 -y"
                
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

        # Copy metadata files
        logging.info("Copying metadata files...")
        shutil.copy(os.path.join(base_dir, "viewer_min_max.json"), os.path.join(out_dir, "viewer_min_max.json"))
        shutil.copy(os.path.join(base_dir, "min_max.json"), os.path.join(out_dir, "min_max.json"))
        shutil.copy(os.path.join(base_dir, "group_info.json"), os.path.join(out_dir, "group_info.json"))
        logging.info("Metadata files copied successfully")

    logging.info("Encoding process completed successfully")
    print("finish")
