import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from models.colorization_model import ColorizationModel
from utils.dataset_loader import GrayscaleColorizationDataset

def train_model(dataset_dir, model_save_path='colorization_model.pth', 
                num_epochs=50, batch_size=4, learning_rate=0.001):
    """
    Train the colorization model
    
    Args:
        dataset_dir: Directory containing training images
        model_save_path: Path to save the trained model
        num_epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
    """
    
    # Check for GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataset and dataloader
    dataset = GrayscaleColorizationDataset(dataset_dir)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    # Initialize model
    model = ColorizationModel().to(device)
    
    # Loss function and optimizer
    criterion = nn.MSELoss()  # Mean Squared Error loss
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop
    train_losses = []
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        
        progress_bar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{num_epochs}')
        
        for batch_idx, (gray_images, color_images) in enumerate(progress_bar):
            # Move data to device
            gray_images = gray_images.to(device)
            color_images = color_images.to(device)
            
            # Forward pass
            outputs = model(gray_images)
            
            # Calculate loss
            loss = criterion(outputs, color_images)
            
            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({'Loss': loss.item()})
        
        # Calculate average loss for the epoch
        avg_loss = epoch_loss / len(dataloader)
        train_losses.append(avg_loss)
        
        print(f'Epoch [{epoch+1}/{num_epochs}], Average Loss: {avg_loss:.4f}')
        
        # Save model checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = f'checkpoint_epoch_{epoch+1}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f'Checkpoint saved to {checkpoint_path}')
    
    # Save final model
    torch.save(model.state_dict(), model_save_path)
    print(f'Final model saved to {model_save_path}')
    
    # Plot training loss
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Over Epochs')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_loss.png')
    plt.show()
    
    return model

if __name__ == "__main__":
    # Update this path to your dataset directory
    dataset_path = "dataset/images"
    
    if not os.path.exists(dataset_path):
        print(f"Dataset directory {dataset_path} not found!")
        print("Please create a 'dataset/images' directory and add your color images there.")
    else:
        model = train_model(
            dataset_dir=dataset_path,
            model_save_path='trained_colorization_model.pth',
            num_epochs=30,  # Adjust based on your dataset size
            batch_size=8,   # Adjust based on your GPU memory
            learning_rate=0.0005
        )