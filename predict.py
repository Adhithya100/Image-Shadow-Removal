import os
import glob
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image

# ==========================================
# 1. ARCHITECTURE (Must match your train.py)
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
# 2. INFERENCE LOGIC (960x720 Resize)
# ==========================================

def predict():
    # Paths
    val_dir = r"/mnt/c/Users/Goutham Siva/Downloads/Ntire_Challenge/dataset/test"
    checkpoint_path = "checkpoint_epoch_100.pth"
    output_dir = "results"
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Model
    model = ShadowFormer().to(device)
    if not os.path.exists(checkpoint_path):
        print(f"Error: {checkpoint_path} not found!")
        return
    
    # Load weights
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded weights from {checkpoint_path}")

    # 2. Transforms
    # Input must match the training size (224x224)
    input_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # NEW: Output transform to resize back to 960x720
    output_resize = transforms.Resize((720, 960)) 

    # 3. Process Images
    in_files = sorted(glob.glob(os.path.join(val_dir, '*_in.png')))
    if not in_files:
        in_files = [f for f in sorted(glob.glob(os.path.join(val_dir, '*.png'))) if '_gt.png' not in f]

    print(f"Processing {len(in_files)} images and resizing to 960x720...")

    with torch.no_grad():
        for img_path in in_files:
            filename = os.path.basename(img_path)
            
            # Load and Input Transform
            img = Image.open(img_path).convert("RGB")
            input_tensor = input_transform(img).unsqueeze(0).to(device)
            
            # Predict
            output = model(input_tensor)
            
            # Denormalize to [0, 1] range
            output = output * 0.5 + 0.5
            
            # NEW: Resize back to original target (960x720)
            # PyTorch expects (Height, Width) in Resize, so we pass (720, 960)
            final_output = output_resize(output)
            
            # Save
            save_path = os.path.join(output_dir, filename)
            save_image(final_output, save_path)
            
    print(f"Finished! Processed images are in the '{output_dir}' folder.")

if __name__ == '__main__':
    predict()