import os
import os.path as osp

import time

def get_ply_vertex_count(file_path):
    """
    读取PLY文件中element vertex的数量，不加载整个文件
    
    参数:
        file_path: PLY文件路径
    返回:
        顶点数量（int），若未找到则返回None
    """
    with open(file_path, 'rb') as f:
        header_data = f.read(1024)
    
    # 转换为字符串（处理可能的编码问题）
    try:
        header_str = header_data.decode('utf-8', errors='ignore')
    except UnicodeDecodeError:
        return None
    
    for line in header_str.split('\n'):
        line = line.strip()
        if line.startswith('element vertex'):
            parts = line.split()
            if len(parts) == 3 and parts[2].isdigit():
                return int(parts[2])
    
    return None


def find_max_vertex_count(data_root_dir):
    max_vc = 0
    for i in os.listdir(osp.join(data_root_dir, 'ply')):
        ply_path = osp.join(data_root_dir, 'ply', i)
        vc = get_ply_vertex_count(ply_path)
        if vc > max_vc:
            max_vc = vc
    return max_vc

def encode_data(category, group_size=20, output_dir='./output/', sh_degree=0, max_sh_degree=2):
    datasets = os.listdir(osp.join(DATA_ROOT_DIR, category))
    metrics = {}
    print(datasets)
    

    for data in datasets:
        input_path = osp.join(DATA_ROOT_DIR, category, data)
        frame_end = len(os.listdir(input_path + '/ply'))
        frame_end = frame_end // group_size * group_size
        
        image_save_path = osp.join(output_dir, data, "feature_image")
        
        print(f"Processing dataset: {data}")
        max_vertex_count = find_max_vertex_count(input_path)
        print(f"max vertex count: {max_vertex_count}")
        
        st = time.time()
        print(f"python compress_ckpt_2_image_with_sogs.py -s {input_path} -o {image_save_path} --max_sh_degree {max_sh_degree} --max_vertex_count {max_vertex_count}  --frame_start 0 --frame_end {frame_end} --group_size {group_size}")
        os.system(f"python compress_ckpt_2_image_with_sogs.py -s {input_path} -o {image_save_path} --max_sh_degree {max_sh_degree} --max_vertex_count {max_vertex_count}  --frame_start 0 --frame_end {frame_end} --group_size {group_size}")
        encode_time1 = time.time() - st
        print(f"encode time part 1: {encode_time1}s")
        
        for qp in qps:
            for codec in codecs:
                video_save_path = osp.join(output_dir, data, "feature_video_" + codec, "qp_" + str(qp))
                st = time.time()
                print(f"python compress_sogs_image_2_video.py -i {image_save_path} -o {video_save_path} --sh_degree {sh_degree} --frame_start 0 --frame_end {frame_end} --group_size {group_size} --qp {qp} --codec {codec}")
                os.system(f"python compress_sogs_image_2_video.py -i {image_save_path} -o {video_save_path} --sh_degree {sh_degree} --frame_start 0 --frame_end {frame_end} --group_size {group_size} --qp {qp} --codec {codec}")
                encode_time2 = time.time() - st
                print(f"encode time part 2: {encode_time2}s")
                print(f"Total encode time for {data} qp {qp} codec {codec}: {encode_time1 + encode_time2}s")
                
            

if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    # qps = [0, 5, 10, 15, 20, 22, 25, 30, 35, 40, 45, 50]
    # qps = [0, 10, 20, 25, 30, 35, 40, 45, 50]
    # codecs = ['libx264', 'libx265']
    codecs = ['libx264']
    
    DATA_ROOT_DIR = 'data/'
    
    category = 'mv-motion'
    group_size = 20
    qps = [20]
    output_dir = 'output/mv-motion/'
    max_sh_degree = 3
    # encode_data(category, group_size, output_dir, sh_degree=max_sh_degree, max_sh_degree=max_sh_degree)

    
    
    # test one single same
    category = 'lhm'
    # group_size = 20
    qps = [20]
    output_dir = 'output/lhm/'
    encode_data(category, group_size, output_dir, sh_degree=0)
