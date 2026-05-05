import torch

def get_pretrained_model():
    # Importing NAFNet directly from the research repo (Megvii)
    # This avoids you having to define any classes or layers.
    model = torch.hub.load('megvii-research/NAFNet', 'NAFNet_Width64', pretrained=True)
    
    # NTIRE 2026 data might have different dimensions, 
    # but NAFNet is fully convolutional and handles variable sizes.
    return model