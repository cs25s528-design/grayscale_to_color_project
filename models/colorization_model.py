import torch
import torch.nn as nn
import torch.nn.functional as F

class ColorizationModel(nn.Module):
    def __init__(self, input_channels=1, output_channels=3, hidden_dim=128):
        super(ColorizationModel, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # Downsample 1
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # Downsample 2
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # Downsample 3
        )
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            # Upsample 1
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(hidden_dim, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(1),  # Keep spatial dimensions
            
            # Upsample 2
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(1),  # Keep spatial dimensions
            
            # Upsample 3
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            # Final convolution to get RGB output
            nn.Conv2d(64, output_channels, kernel_size=3, padding=1),
            nn.Sigmoid()  # Output values between 0 and 1
        )
    
    def forward(self, x):
        # x shape: [batch_size, 1, H, W] - grayscale image
        x = self.encoder(x)
        x = self.bottleneck(x)
        x = self.decoder(x)
        # Output shape: [batch_size, 3, H, W] - RGB image
        return x