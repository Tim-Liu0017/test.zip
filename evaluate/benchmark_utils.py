import sys
import os
project_root = os.path.abspath("/mnt/data5/liangzhicheng/git/4D/zip3dv/baseline/FCGS")
sys.path.append('/mnt/data5/liangzhicheng/git/4D/zip3dv/baseline/FCGS')

import sys, os, math, numpy as np, torch
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
import lpips

import argparse
from tqdm.auto import trange



# 分辨率 / 视角
W, H     = 960, 1280     # 渲染分辨率
FOVY_DEG = 45.0          # 垂直 FOV（度）
WHITE_BG = True          # 白底就 True，黑底 False
SH_DEG   = 3             # 读取 .ply 时的 SH 阶数（一般 3/4/5 看模型）

# 轨迹（环绕一圈）
N_VIEWS  = 10           # 渲染张数
RADIUS   = 3          # 轨道半径（按场景尺度调）
ELEV_DEG = 0          # 相机仰角（度）

device = "cuda" if torch.cuda.is_available() else "cpu"



def init_official_configs():
    from arguments import ModelParams, PipelineParams
    """用官方风格创建 Pipeline/Model 配置（兼容 render.py 的参数系统）"""
    parser = argparse.ArgumentParser(description="jupyter-render")
    model_params = ModelParams(parser)
    pipe_params  = PipelineParams(parser)
    # 不从命令行读参数，给空列表即可
    opt = parser.parse_args([])
    return model_params.extract(opt), pipe_params.extract(opt)

def look_at_RT(
    cam_pos,
    target=np.array([0.,0.,0.], dtype=np.float32),
    up_world=np.array([0.,1.,0.], dtype=np.float32),
):
    """构建世界到相机的 R、T（右、上、-前）"""
    forward = (target - cam_pos).astype(np.float32)
    forward /= np.linalg.norm(forward) + 1e-8
    right = np.cross(forward, up_world)
    right /= np.linalg.norm(right) + 1e-8
    up = np.cross(right, forward)

    R = np.stack([right, up, forward], axis=1).astype(np.float32)
    T = (-R @ cam_pos.astype(np.float32)).astype(np.float32)
    return R, T


def calculate_psnr(img1_path, img2_path):
    image1 = cv2.imread(img1_path)  # 第一张图片
    image2 = cv2.imread(img2_path)  # 第二张图片

    # Convert to RGB if needed (OpenCV loads in BGR)
    if image1.shape[2] == 3:
        image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
        image2 = cv2.cvtColor(image2, cv2.COLOR_BGR2RGB)

    # 确保两张图像的大小相同
    assert image1.shape == image2.shape, "Images must have the same dimensions!"

    # Create mask for non-white areas in image1 (all channels must be 255 for white)
    mask = ~np.all(image1 == 255, axis=-1)

    # If all pixels are white (mask is empty), return inf
    if not np.any(mask):
        return float('inf')

    # Apply mask to both images - direct masking for PSNR is appropriate
    image1_masked = image1[mask]
    image2_masked = image2[mask]

    # 计算 MSE (均方误差) - only on non-white pixels
    mse = np.mean((image1_masked - image2_masked) ** 2)

    # 如果 MSE 为 0，则两张图片完全相同，PSNR 为无穷大
    if mse == 0:
        psnr = float('inf')
    else:
        # 计算 PSNR (峰值信噪比)
        max_pixel = 255.0  # 对于 8 位图像，像素值范围为 0 到 255
        psnr = 10 * np.log10((max_pixel ** 2) / mse)
    
    return psnr


def calculate_average_psnr(folder1, folder2):
    files_name = sorted(os.listdir(folder1))
    total_psnr = 0.0
    count = 0
    
    for file_name in files_name:
        img1_path = os.path.join(folder1, file_name)
        img2_path = os.path.join(folder2, file_name)
        psnr = calculate_psnr(img1_path, img2_path)
        total_psnr += psnr
        count += 1
        
    average_psnr = total_psnr / count if count > 0 else 0
    return average_psnr


def calculate_ssim(img1_path, img2_path):
    """Calculate SSIM between two images, excluding white areas"""
    image1 = cv2.imread(img1_path)
    image2 = cv2.imread(img2_path)
    
    # Convert BGR to RGB
    image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
    image2 = cv2.cvtColor(image2, cv2.COLOR_BGR2RGB)
    
    # Create mask for non-white areas (all channels must be 255 for white)
    mask = ~np.all(image1 == 255, axis=-1)
    
    # If all pixels are white, return 1.0 (perfect similarity)
    if not np.any(mask):
        return 1.0
    
    # Instead of cropping, we'll mask the images by setting white pixels to a consistent value
    # This preserves spatial structure while excluding white areas from SSIM calculation
    image1_masked = image1.copy().astype(np.float64)
    image2_masked = image2.copy().astype(np.float64)
    
    # Set white areas to 0 in both images
    image1_masked[~mask] = 0
    image2_masked[~mask] = 0
    
    # Calculate SSIM for each channel separately, but only on the masked region
    ssim_values = []
    for i in range(3):  # For RGB channels
        # For SSIM calculation, we need to handle the fact that masked areas are now 0
        # We can either crop to bounding box or use the full image with masked areas
        # Using full image with masked areas set to 0
        ssim_val = ssim(image1_masked[:, :, i], image2_masked[:, :, i], 
                        data_range=255, 
                        win_size=min(7, min(image1_masked.shape[:2])),  # Adjust win_size if image is small
                        )
        ssim_values.append(ssim_val)
    
    return np.mean(ssim_values)


def calculate_average_ssim(folder1, folder2):
    """Calculate average SSIM between corresponding images in two folders"""
    files_name = sorted(os.listdir(folder1))
    total_ssim = 0.0
    count = 0
    
    for file_name in files_name:
        img1_path = os.path.join(folder1, file_name)
        img2_path = os.path.join(folder2, file_name)
        
        if os.path.exists(img1_path) and os.path.exists(img2_path):
            ssim_val = calculate_ssim(img1_path, img2_path)
            total_ssim += ssim_val
            count += 1
    
    average_ssim = total_ssim / count if count > 0 else 0
    return average_ssim


def calculate_dssim(img1_path, img2_path):
    """Calculate DSSIM (Dissimilarity SSIM) between two images
    DSSIM = (1 - SSIM) / 2
    Range: [0, 1] where 0 means identical images, 1 means completely different
    """
    ssim_val = calculate_ssim(img1_path, img2_path)
    dssim_val = (1 - ssim_val) / 2
    return dssim_val


def calculate_average_dssim(folder1, folder2):
    """Calculate average DSSIM between corresponding images in two folders"""
    files_name = sorted(os.listdir(folder1))
    total_dssim = 0.0
    count = 0
    
    for file_name in files_name:
        img1_path = os.path.join(folder1, file_name)
        img2_path = os.path.join(folder2, file_name)
        
        if os.path.exists(img1_path) and os.path.exists(img2_path):
            dssim_val = calculate_dssim(img1_path, img2_path)
            total_dssim += dssim_val
            count += 1
    
    average_dssim = total_dssim / count if count > 0 else 0
    return average_dssim




def calculate_lpips(img1_path, img2_path, net='alex', device=None):
    """Calculate LPIPS between two images, excluding white areas"""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Initialize LPIPS model (only once for efficiency)
    if not hasattr(calculate_lpips, 'lpips_model'):
        calculate_lpips.lpips_model = lpips.LPIPS(net=net).to(device)
    
    # Load and preprocess images
    img1 = Image.open(img1_path).convert('RGB')
    img2 = Image.open(img2_path).convert('RGB')
    
    # Convert to numpy for masking
    img1_np = np.array(img1)
    img2_np = np.array(img2)
    
    # Create mask for non-white areas (all channels must be 255 for white)
    mask = ~np.all(img1_np == 255, axis=-1)
    
    # If all pixels are white, return 0 (no perceptual difference)
    if not np.any(mask):
        return 0.0
    
    # Apply mask by setting white pixels to black (0) - maintains image dimensions
    img1_masked = img1_np.copy()
    img2_masked = img2_np.copy()
    img1_masked[~mask] = 0  # Set white pixels to black
    img2_masked[~mask] = 0  # Set white pixels to black
    
    # Convert back to PIL Images
    img1_pil = Image.fromarray(img1_masked)
    img2_pil = Image.fromarray(img2_masked)
    
    # Convert to tensor and normalize to [-1, 1]
    import torchvision.transforms as transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    img1_tensor = transform(img1_pil).unsqueeze(0).to(device)
    img2_tensor = transform(img2_pil).unsqueeze(0).to(device)
    
    # Calculate LPIPS
    with torch.no_grad():
        lpips_val = calculate_lpips.lpips_model(img1_tensor, img2_tensor)
    
    return lpips_val.item()


# Initialize LPIPS model once
net='alex'
lpips_model = lpips.LPIPS(net=net).to(device)
    
def calculate_average_lpips(folder1, folder2, device=None):
    """Calculate average LPIPS between corresponding images in two folders, excluding white areas"""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
    files_name = sorted(os.listdir(folder1))
    total_lpips = 0.0
    count = 0
    
    import torchvision.transforms as transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    for file_name in files_name:
        img1_path = os.path.join(folder1, file_name)
        img2_path = os.path.join(folder2, file_name)
        
        if os.path.exists(img1_path) and os.path.exists(img2_path):
            # Load and preprocess images
            img1 = Image.open(img1_path).convert('RGB')
            img2 = Image.open(img2_path).convert('RGB')
            
            # Convert to numpy for masking
            img1_np = np.array(img1)
            img2_np = np.array(img2)
            
            # Create mask for non-white areas (all channels must be 255 for white)
            mask = ~np.all(img1_np == 255, axis=-1)
            
            # If all pixels are white, skip this image
            if not np.any(mask):
                continue
            
            # Apply mask by setting white pixels to black (0) - maintains image dimensions
            img1_masked = img1_np.copy()
            img2_masked = img2_np.copy()
            img1_masked[~mask] = 0  # Set white pixels to black
            img2_masked[~mask] = 0  # Set white pixels to black
            
            # Convert back to PIL Images
            img1_pil = Image.fromarray(img1_masked)
            img2_pil = Image.fromarray(img2_masked)
            
            img1_tensor = transform(img1_pil).unsqueeze(0).to(device)
            img2_tensor = transform(img2_pil).unsqueeze(0).to(device)
            
            # Calculate LPIPS
            with torch.no_grad():
                lpips_val = lpips_model(img1_tensor, img2_tensor)
            
            total_lpips += lpips_val.item()
            count += 1
    
    average_lpips = total_lpips / count if count > 0 else 0
    return average_lpips

def get_sum_plys_size(folder_path, frame_num):
    total_size = 0
    for frame in range(frame_num):
        ply_path = os.path.join(folder_path, f"{frame:05d}.ply")
        if os.path.exists(ply_path):
            total_size += os.path.getsize(ply_path)
    return total_size / (1024 ** 2)  # Convert to MB


def get_folder_size(folder_path):
    """用pathlib计算文件夹总大小（字节）"""
    path = Path(folder_path)
    if not path.is_dir():
        raise ValueError(f"{folder_path} 不是有效的文件夹")
    # 递归遍历所有文件并累加大小
    return sum(file.stat().st_size for file in path.rglob('*') if file.is_file()) / (1024 ** 2)



def render_multiview_images(ply_path, out_dir, sh_degree=3):
    # ---- 官方仓库内模块 ----
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel
    from scene.cameras import Camera

    # -----------------------

    # 初始化官方配置
    model_cfg, pipe_cfg = init_official_configs()
    gaussians = GaussianModel(sh_degree=sh_degree)
    gaussians.load_ply(ply_path)
    model_center = gaussians.get_xyz.mean(axis=0).cpu().detach().numpy() # 模型中心
    # 背景 & FOV
    bg = torch.ones(3, device=device) if WHITE_BG else torch.zeros(3, device=device)
    fovy = math.radians(FOVY_DEG)
    fovx = 2.0 * math.atan(math.tan(fovy/2.0) * (W/H))

    with torch.no_grad():
        for i in range(N_VIEWS):
            az = 2 * math.pi * i / N_VIEWS  # 环形路径的角度
            # 设置相机的相对位置，基于模型中心 model_center
            cam_x = model_center[0] + RADIUS * math.cos(az)
            cam_y = model_center[1] 
            cam_z = model_center[2] + RADIUS * math.sin(az) 
            cam_pos = np.array([cam_x, cam_y, cam_z], dtype=np.float32)

            # 计算相机的旋转矩阵和位移向量，使得相机始终看向模型中心
            R, T = look_at_RT(cam_pos, target=model_center)  # 指定相机目标为模型中心
            # print(R, T, cam_pos)
            # 创建一个空白图像作为相机的输入（这里用 dummy_img）
            img = torch.ones(3, H, W)  # 创建一个空白图像张量
            cam = Camera(
                colmap_id=0,
                R=R, T=T,
                FoVx=fovx, FoVy=fovy,
                image=img,
                gt_alpha_mask = None,  # 如果没有 alpha mask，则为 None
                image_name=f"view_{i:03d}.png",
                uid=i,
                data_device=device
            )

            out = render(cam, gaussians, pipe_cfg, bg)
            rgb = (torch.clamp(out["render"], 0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
            Image.fromarray(rgb).save(os.path.join(out_dir, f"view_{i:03d}.png"))
            

def get_ply_vertex_count(file_path):
    """
    读取PLY文件中element vertex的数量，不加载整个文件
    
    参数:
        file_path: PLY文件路径
    返回:
        顶点数量（int），若未找到则返回None
    """
    # 只读取文件开头的一部分（PLY头部通常很小，1024字节足够）
    with open(file_path, 'rb') as f:
        # 读取前1024字节（二进制模式）
        header_data = f.read(1024)
    
    # 转换为字符串（处理可能的编码问题）
    try:
        header_str = header_data.decode('utf-8', errors='ignore')
    except UnicodeDecodeError:
        return None
    
    # 按行分割头部内容
    for line in header_str.split('\n'):
        line = line.strip()
        # 查找包含"element vertex"的行
        if line.startswith('element vertex'):
            # 提取数字部分（格式如 "element vertex 40000"）
            parts = line.split()
            if len(parts) == 3 and parts[2].isdigit():
                return int(parts[2])
    
    # 未找到顶点定义
    return None



