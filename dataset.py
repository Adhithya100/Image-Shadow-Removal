class ShadowDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Reads a flat directory where inputs match *_in.png and 
        ground truths match *_gt.png
        """
        self.root_dir = root_dir
        self.transform = transform
        
        # 1. Find all input files
        self.in_files = sorted(glob.glob(os.path.join(root_dir, '*_in.png')))
        
        if len(self.in_files) == 0:
            print(f"WARNING: No images found in {root_dir}. Check your path!")

    def __len__(self):
        return len(self.in_files)

    def __getitem__(self, idx):
        # 1. Get Input File Path
        in_path = self.in_files[idx]
        
        # 2. Deduce Ground Truth Path (Swap '_in.png' with '_gt.png')
        gt_path = in_path.replace('_in.png', '_gt.png')
        
        # Safety check to ensure GT exists
        if not os.path.exists(gt_path):
            # Fallback: try different casing or extensions if needed, 
            # but usually NTIRE datasets are consistent.
            raise FileNotFoundError(f"Ground truth not found for {in_path}")

        # 3. Load Images
        input_img = Image.open(in_path).convert("RGB")
        gt_img = Image.open(gt_path).convert("RGB")
        
        # 4. Handle Missing Mask
        # Since your folder doesn't have masks, we create a blank placeholder.
        # This prevents the code from crashing.
        w, h = input_img.size
        mask_img = Image.new("L", (w, h), color=0) # Black mask (dummy)

        # 5. Apply Transforms
        if self.transform:
            input_img = self.transform(input_img)
            gt_img = self.transform(gt_img)
            mask_img = self.transform(mask_img)

        return input_img, mask_img, gt_img