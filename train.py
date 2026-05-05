import os
import glob
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.utils import save_image
from PIL import Image

# ==========================================
# 1. ARCHITECTURE (4GB VRAM Optimized)
# ==========================================

class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.dim = dim
        self.window_size = window_size 
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.view(B, H // self.window_size, self.window_size, W // self.window_size, self.window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, self.window_size * self.window_size, C)
        B_w, N_w, _ = windows.shape
        qkv = self.qkv(windows).reshape(B_w, N_w, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B_w, N_w, C)
        x = self.proj(x)
        x = x.view(B, H // self.window_size, W // self.window_size, self.window_size, self.window_size, C)
        return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, N, C)

class Block(nn.Module):
    def __init__(self, dim, num_heads, window_size=8):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
    def forward(self, x, H, W):
        x = x + self.attn(self.norm1(x), H, W)
        x = x + self.mlp(self.norm2(x))
        return x

class ShadowFormer(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 32, 3, 1, 1)
        self.layer1 = Block(32, 1, window_size=8)
        self.down = nn.Conv2d(32, 64, 3, 2, 1)
        self.layer2 = Block(64, 2, window_size=8)
        self.up = nn.ConvTranspose2d(64, 32, 2, 2)
        self.final = nn.Conv2d(32, 3, 3, 1, 1)
    def forward(self, x):
        res = x
        x = self.patch_embed(x)
        B, C, H, W = x.shape
        x_f = x.flatten(2).transpose(1, 2)
        x_f = self.layer1(x_f, H, W)
        x = x_f.transpose(1, 2).reshape(B, 32, H, W)
        skip = x
        x = self.down(x)
        _, _, H2, W2 = x.shape
        x_f2 = x.flatten(2).transpose(1, 2)
        x_f2 = self.layer2(x_f2, H2, W2)
        x = x_f2.transpose(1, 2).reshape(B, 64, H2, W2)
        x = self.up(x) + skip
        return self.final(x) + res

# ==========================================
# 2. DATASET (Fixed Sync & Mirroring)
# ==========================================

class ShadowDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.in_files = sorted(glob.glob(os.path.join(root_dir, '*_in.png')))
        if not self.in_files:
            self.in_files = [f for f in sorted(glob.glob(os.path.join(root_dir, '*.png'))) if '_gt.png' not in f]
        if not self.in_files: raise ValueError(f"No images in {root_dir}")

    def __len__(self): 
        return len(self.in_files)

    def __getitem__(self, idx):
        in_p = self.in_files[idx]
        gt_p = in_p.replace('_in.', '_gt.')
        if not os.path.exists(gt_p): gt_p = in_p
        
        img = Image.open(in_p).convert("RGB")
        gt = Image.open(gt_p).convert("RGB")

        # Resize both
        img = TF.resize(img, (224, 224))
        gt = TF.resize(gt, (224, 224))

        # Synchronized Flip (Fixes mirroring)
        if random.random() > 0.5:
            img = TF.hflip(img)
            gt = TF.hflip(gt)

        # Color Jitter (Input only)
        jitter = transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)
        img = jitter(img)

        # To Tensor & Normalize
        img = TF.to_tensor(img)
        gt = TF.to_tensor(gt)
        img = TF.normalize(img, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        gt = TF.normalize(gt, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

        return img, gt

# ==========================================
# 3. LOSS & TRAINING
# ==========================================

class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights='DEFAULT').features
        self.slice = nn.Sequential(*list(vgg.children())[:18]).eval()
        for param in self.parameters(): param.requires_grad = False
    def forward(self, x, y):
        return F.mse_loss(self.slice(x), self.slice(y))

def train():
    base = r"/mnt/c/Users/Goutham Siva/Downloads/Ntire_Challenge/dataset"
    ckpt_path = "checkpoint_epoch_66.pth"
    device = torch.device('cuda')
    os.makedirs("samples", exist_ok=True)

    loader = DataLoader(ShadowDataset(os.path.join(base, "train")), batch_size=1, shuffle=True)
    model = ShadowFormer().to(device)
    
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict({k.replace('module.', ''): v for k, v in state.items()}, strict=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    scaler = torch.amp.GradScaler('cuda') 
    criterion_pixel = nn.L1Loss()
    criterion_vgg = PerceptualLoss().to(device)

    print("Starting Training (VGG + Sync Aug)...")
    for epoch in range(66,100):
        model.train()
        for i, (img, gt) in enumerate(loader):
            img, gt = img.to(device), gt.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                output = model(img)
                loss = criterion_pixel(output, gt) + (0.05 * criterion_vgg(output, gt))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if i % 100 == 0: print(f"Ep {epoch+1} Step {i} Loss {loss.item():.4f}")
        
        save_image(torch.cat([img*0.5+0.5, output*0.5+0.5, gt*0.5+0.5], dim=3), f"samples/ep_{epoch+1}.png")
        torch.save(model.state_dict(), f"checkpoint_epoch_{epoch+1}.pth")

if __name__ == '__main__':
    train()