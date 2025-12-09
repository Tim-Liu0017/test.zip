import os
import numpy as np
import plyfile
import json
import cv2

import argparse


parser = argparse.ArgumentParser()
parser.add_argument("-s", "--source", type=str)
parser.add_argument("--neural", action='store_true')
parser.add_argument("-i", "--input", type=str)
parser.add_argument("-o", "--output", type=str)    
parser.add_argument("--image_path", type=str)    
parser.add_argument("--frame_start", type=int, default=0)
parser.add_argument("--frame_end", type=int, default=40)
parser.add_argument("--group_size", type=int, default=20)
parser.add_argument("--interval", type=int, default=1)
parser.add_argument("--sh_degree", type=int, default=0)
parser.add_argument("--codec", type=str, default="libx264")
parser.add_argument("--qp", type=int, default=25)
args = parser.parse_args()

qp = args.qp

if args.input:
    # video codec evaluation
    feature_video_path = args.input
    
elif args.neural:
    # neural codec evaluation
    input_path = args.source
    feature_video_path = os.path.join(input_path, "neural_reconstructed_videos")
    output_path = os.path.join(input_path, "decompressed_ply_qp_" + str(args.qp))
else:
    input_path = args.source
    feature_video_path = os.path.join(input_path, "feature_video_"+args.codec) + "/png_all_" + str(qp)

min_max_path = os.path.join(feature_video_path, "min_max.json")
output_path = args.output
if not output_path:
    output_path = os.path.join(input_path, "decompressed_ply_qp_" + str(args.qp))

start = args.frame_start
end = args.frame_end
group_size = args.group_size
interval = args.interval
qp = args.qp
sh_degree = args.sh_degree
sh_N = 3 * (sh_degree + 1) ** 2
f_rest_num = sh_N - 3  # number of SH coefficients excluding DC and the first 3 (l=1) coefficients
num_attributes = 3 + 3 + sh_N + 1 + 3 + 4  # 3 for position, 3 for normal, 3 for f_dc, sh_N for f_rest, 1 for opacity, 3 for scale, 4 for rotation
num_video = len(os.listdir(feature_video_path + "/group0"))  # 3 for position, 3 for normal, 3 for f_dc, sh_number for f_rest, 1 for opacity, 3 for scale, 4 for rotation
print(f"num_video: {num_video}, num_attributes: {num_attributes}")
assert num_video == num_attributes  # position is stored in 6 videos (2 for each channel), normal is not stored

if not os.path.exists(output_path):
    os.makedirs(output_path)

def read_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(gray_frame)
    return frames

def get_attribute():
    attribute_names = []
    attribute_names.append('x')
    attribute_names.append('y')
    attribute_names.append('z')
    attribute_names.append('nx')
    attribute_names.append('ny')
    attribute_names.append('nz')
    for i in range(3):
        attribute_names.append('f_dc_' + str(i))
    for i in range(45):
        attribute_names.append('f_rest_' + str(i))
    attribute_names.append('opacity')
    for i in range(3):
        attribute_names.append('scale_' + str(i))
    for i in range(4):
        attribute_names.append('rot_' + str(i))

    return attribute_names

def denormalize_uint8(data, min_val, max_val):
    return data / 255.0 * (max_val - min_val) + min_val

def denormalize_uint16(data, min_val, max_val):
    return data / (2 ** 16 - 1) * (max_val - min_val) + min_val

def reconstruct_ply_from_images(frame, num_attributes, image_size, input_folder, min_max_info):
    reconstructed_data = np.zeros((image_size * image_size, num_attributes), dtype=float)
    
    for i in range(num_attributes):
        img_path = os.path.join(input_folder, f"{frame}_{i}.png")
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED).astype(np.float32)
        
        min_val = float(min_max_info[f'{frame}_{i}_min'])
        max_val = float(min_max_info[f'{frame}_{i}_max'])
        
        img_denormalized = denormalize_uint16(img, min_val, max_val)
        
        reconstructed_data[:, i] = img_denormalized.flatten()
        
    actual_num_points = min_max_info[f'{frame}_num']
    reconstructed_data = reconstructed_data[:actual_num_points]
    
    return reconstructed_data, actual_num_points

def save_ply(residual, output_file):
    n, k = residual.shape

    attribute_names = []
    attribute_names.append('x')
    attribute_names.append('y')
    attribute_names.append('z')
    attribute_names.append('nx')
    attribute_names.append('ny')
    attribute_names.append('nz')
    for i in range(3):
        attribute_names.append('f_dc_' + str(i))
    for i in range(f_rest_num):
        attribute_names.append('f_rest_' + str(i))
    attribute_names.append('opacity')
    for i in range(3):
        attribute_names.append('scale_' + str(i))
    for i in range(4):
        attribute_names.append('rot_' + str(i))

    assert k == len(attribute_names)

    with open(output_file, 'wb') as ply_file:
        ply_file.write(b"ply\n")
        ply_file.write(b"format binary_little_endian 1.0\n")
        ply_file.write(b"element vertex %d\n" % n)
        
        for attribute_name in attribute_names:
            ply_file.write(b"property float %s\n" % attribute_name.encode())
        
        ply_file.write(b"end_header\n")
        
        for i in range(n):
            vertex_data = residual[i].astype(np.float32).tobytes()
            ply_file.write(vertex_data)

with open(min_max_path, "r") as f:
    min_max_info = json.load(f)

group_idx = 0
for frame in range(start, end, group_size * interval):
    group_start = frame
    group_end = min(frame + group_size * interval, end)
    print(group_start, group_end)

    group_video_path = os.path.join(feature_video_path, f"group{group_idx}")
    videos = sorted(os.listdir(group_video_path), key=lambda x: int(x.split(".")[0]))
    group_video_data = {}
    for video in videos:
        video_path = os.path.join(group_video_path, video)
        video_ind = int(video.split(".")[0])
        frames = read_video(video_path)
        group_video_data[video_ind] = frames
    group_idx += 1

    group_frame_idx = 0
    # reconstruct a group
    for group_frame in range(group_start, group_end, int(interval)):
        if f'{group_frame}_num' not in min_max_info:
            print(f"frame {group_frame} not encoded, skip")
            continue
        group_frame_data = np.zeros((min_max_info[f'{group_frame}_num'], num_attributes), dtype=float)
        # position
        for att in range(3):
            # concat uint8 to uint16
            image_even = group_video_data[att * 2][group_frame_idx]
            image_odd = group_video_data[att * 2 + 1][group_frame_idx]
            # image_even[:attribute_data_reshaped.shape[0], :] += (attribute_data_reshaped & 0xff)
            # image_odd[:attribute_data_reshaped.shape[0], :] += (attribute_data_reshaped >> 8)
            image_even = image_even.astype(np.uint16)
            image_odd = image_odd.astype(np.uint16)
            image = image_even + (image_odd << 8)
            # denormalize
            min_val = float(min_max_info[f'{group_frame}_{att}_min'])
            max_val = float(min_max_info[f'{group_frame}_{att}_max'])
            group_frame_data[:, att] = denormalize_uint16(image, min_val, max_val).flatten()[:min_max_info[f'{group_frame}_num']]
        
        attribute_names = get_attribute()
        for att in range(3, num_attributes):
            if att in [3, 4, 5]:  # att+3 = 6,7,8 for normals, which not encoded
                continue
            
            image = group_video_data[att + 3][group_frame_idx] # +3 because position is stored in 6 videos
            # denormalize
            min_val = float(min_max_info[f'{group_frame}_{att}_min'])
            max_val = float(min_max_info[f'{group_frame}_{att}_max'])
            
            data = denormalize_uint8(image, min_val, max_val).flatten()[:min_max_info[f'{group_frame}_num']]
            
            # if att == range(3, num_attributes)[-8]:  # opacity
            #     # Reverse sigmoid: if sigmoid(x) = 1/(1+exp(-x)), then x = log(y/(1-y))
            #     # Clamp data to avoid numerical issues
            #     data = np.clip(data, 1e-8, 1 - 1e-8)
            #     data = np.log(data / (1 - data))
            # elif att in range(3, num_attributes)[-7:-4]:  # scale
            #     # Reverse exp: if y = exp(x), then x = log(y)
            #     # Ensure data is positive since it came from exp()
            #     data = np.clip(data, 1e-8, None)
            #     data = np.log(data)
            # elif att in range(3, num_attributes)[-4:]:  # rotation
            #     # No reverse needed for normalized quaternions, they remain as is
            #     pass
            
            group_frame_data[:, att] = data
        
        # save ply
        save_ply(group_frame_data, os.path.join(output_path, f"{group_frame}.ply"))

        group_frame_idx += 1
