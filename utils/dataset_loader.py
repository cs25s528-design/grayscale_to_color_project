import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from .image_utils import rgb_to_grayscale

class GrayscaleColorizationDataset(Dataset):
    def __init__(self, dataset_dir, transform=None, target_size=(256, 256)):
        """
        Dataset for grayscale to color image conversion.
        
        Args:
            dataset_dir: Directory containing color images
            transform: Optional transforms
            target_size: Target size for images
        """
        self.dataset_dir = dataset_dir
        self.target_size = target_size
        
        # Get all image files
        self.image_files = []
        for root, dirs, files in os.walk(dataset_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    self.image_files.append(os.path.join(root, file))
        
        if not self.image_files:
            raise ValueError(f"No images found in {dataset_dir}")
        
        # Default transforms if none provided
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize(target_size),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transform
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load color image
        img_path = self.image_files[idx]
        
        try:
            # Load and convert to RGB
            color_img = Image.open(img_path).convert('RGB')
            
            # Apply transforms
            if self.transform:
                color_img = self.transform(color_img)
            
            # Convert to numpy for grayscale conversion
            color_np = color_img.permute(1, 2, 0).numpy() * 255
            color_np = color_np.astype(np.uint8)
            
            # Convert to grayscale
            gray_np = rgb_to_grayscale(color_np)
            
            # Convert back to tensor
            gray_tensor = torch.from_numpy(gray_np).float() / 255.0
            gray_tensor = gray_tensor.unsqueeze(0)  # Add channel dimension
            
            return gray_tensor, color_img
        
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a dummy image if there's an error
            dummy_gray = torch.zeros(1, self.target_size[0], self.target_size[1])
            dummy_color = torch.zeros(3, self.target_size[0], self.target_size[1])
            return dummy_gray, dummy_color