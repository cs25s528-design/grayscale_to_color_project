import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

def load_image(image_path, target_size=(256, 256)):
    """Load and preprocess an image"""
    # Read image
    # Use unchanged flag so we can detect single-channel images reliably
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")
    # If image has alpha channel, drop it
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]

    # If image is single-channel (grayscale), keep as 2D array and resize accordingly
    if img.ndim == 2:
        img = cv2.resize(img, target_size)
        return img

    # If image is color (BGR), convert BGR to RGB then resize
    if img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        return img

    # Fallback: try to resize and return
    img = cv2.resize(img, target_size)
    return img

def rgb_to_grayscale(rgb_image):
    """Convert RGB image to grayscale using standard coefficients"""
    # If already single-channel, assume it's grayscale and return as uint8
    if rgb_image is None:
        raise ValueError("rgb_image is None")

    if rgb_image.ndim == 2:
        if rgb_image.dtype != np.uint8:
            gray = (rgb_image * 255).astype(np.uint8) if rgb_image.max() <= 1.0 else rgb_image.astype(np.uint8)
        else:
            gray = rgb_image
        return gray

    # Convert to float for calculation
    rgb_float = rgb_image.astype(np.float32) / 255.0

    # Standard coefficients for RGB to grayscale
    alpha_1 = 0.299  # Red coefficient
    alpha_2 = 0.587  # Green coefficient
    alpha_3 = 0.114  # Blue coefficient

    # Calculate grayscale
    gray = (alpha_1 * rgb_float[:, :, 0] + 
            alpha_2 * rgb_float[:, :, 1] + 
            alpha_3 * rgb_float[:, :, 2])

    # Convert back to 0-255 range
    gray = (gray * 255).astype(np.uint8)

    return gray

def prepare_tensors(grayscale_img, rgb_img=None):
    """Prepare images as tensors for model input"""
    # Convert grayscale to tensor
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    # Add channel dimension to grayscale if needed
    if len(grayscale_img.shape) == 2:
        grayscale_img = np.expand_dims(grayscale_img, axis=2)
    
    # Convert to tensor
    gray_tensor = transform(grayscale_img).unsqueeze(0)  # Add batch dimension
    
    if rgb_img is not None:
        rgb_tensor = transform(rgb_img).unsqueeze(0)
        return gray_tensor, rgb_tensor
    
    return gray_tensor

def display_results(input_gray, output_rgb, original_rgb=None):
    """Display input grayscale, output RGB, and optionally original RGB"""
    fig, axes = plt.subplots(1, 3 if original_rgb is not None else 2, figsize=(15, 5))
    
    # Display input grayscale
    axes[0].imshow(input_gray, cmap='gray')
    axes[0].set_title('Input Grayscale Image')
    axes[0].axis('off')
    
    # Display output RGB
    axes[1].imshow(output_rgb)
    axes[1].set_title('Output Color Image')
    axes[1].axis('off')
    
    # Display original RGB if provided
    if original_rgb is not None:
        axes[2].imshow(original_rgb)
        axes[2].set_title('Original Color Image')
        axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()

def save_results(input_gray, output_rgb, save_path='output_results.png'):
    """Save results to a file"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    axes[0].imshow(input_gray, cmap='gray')
    axes[0].set_title('Input Grayscale')
    axes[0].axis('off')
    
    axes[1].imshow(output_rgb)
    axes[1].set_title('Output Color')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def fallback_colorize(grayscale_img, colormap=cv2.COLORMAP_JET):
    """Generate a pseudo-colored RGB image from a single-channel grayscale image.

    This is a fallback used when no trained model is available. It applies an OpenCV
    colormap to the grayscale image to produce a colorful visualization.
    """
    if grayscale_img is None:
        raise ValueError("grayscale_img is None")

    # Ensure grayscale is uint8
    if grayscale_img.dtype != np.uint8:
        if grayscale_img.max() <= 1.0:
            gray_u8 = (grayscale_img * 255).astype(np.uint8)
        else:
            gray_u8 = grayscale_img.astype(np.uint8)
    else:
        gray_u8 = grayscale_img

    # Apply colormap (returns BGR)
    colored_bgr = cv2.applyColorMap(gray_u8, colormap)

    # Convert to RGB
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    return colored_rgb