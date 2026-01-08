import torch
import cv2
import numpy as np
import os
import argparse
from PIL import Image
import matplotlib.pyplot as plt

from models.colorization_model import ColorizationModel
from utils.image_utils import load_image, rgb_to_grayscale, prepare_tensors, display_results, save_results, fallback_colorize

def colorize_image(model, grayscale_img_path, output_path=None, model_path='trained_colorization_model.pth'):
    """
    Colorize a grayscale image
    
    Args:
        model: The colorization model
        grayscale_img_path: Path to input grayscale image
        output_path: Path to save output (optional)
        model_path: Path to trained model weights
    """
    
    # Check if file exists
    if not os.path.exists(grayscale_img_path):
        raise FileNotFoundError(f"Input image not found: {grayscale_img_path}")
    
    # Check for GPU and move model to device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # Determine if weights exist so we can optionally fall back
    weights_loaded = False
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        weights_loaded = True
        print(f"Loaded model weights from {model_path}")
    else:
        print(f"Warning: Model weights not found at {model_path}. Using fallback colorization.")

    # Set model to evaluation mode
    model.eval()
    
    # Load and preprocess image
    try:
        # Try to load as color image first
        color_img = load_image(grayscale_img_path, target_size=(256, 256))
        # Check if image is already grayscale (2D) or color (H,W,3)
        if isinstance(color_img, np.ndarray) and color_img.ndim == 3 and color_img.shape[2] == 3:
            # Convert color image to grayscale for input
            input_gray = rgb_to_grayscale(color_img)
            original_rgb = color_img
        elif isinstance(color_img, np.ndarray) and color_img.ndim == 2:
            # Image is already grayscale
            input_gray = color_img
            original_rgb = None
        else:
            # Fallback: try to convert first channel to grayscale
            try:
                input_gray = color_img[:, :, 0]
            except Exception:
                raise ValueError("Loaded image has unexpected shape")
            original_rgb = None
            
    except Exception as e:
        print(f"Error loading image: {e}")
        return
    
    # Prepare input tensor
    input_tensor = prepare_tensors(input_gray)
    input_tensor = input_tensor.to(device)

    # If no trained weights available, use fallback colorization to produce a visible result
    if not weights_loaded:
        output_rgb = fallback_colorize(input_gray)
    else:
        # Perform inference
        with torch.no_grad():
            output_tensor = model(input_tensor)

        # Convert output to numpy image
        output_rgb = output_tensor.squeeze(0).cpu().numpy()
        output_rgb = np.transpose(output_rgb, (1, 2, 0))  # CHW to HWC
        output_rgb = np.clip(output_rgb * 255, 0, 255).astype(np.uint8)
    
    # Display results
    print(f"Input grayscale image shape: {input_gray.shape}")
    print(f"Output color image shape: {output_rgb.shape}")
    
    display_results(input_gray, output_rgb, original_rgb)
    
    # Save results if output path is specified
    if output_path:
        save_results(input_gray, output_rgb, output_path)
        print(f"Results saved to {output_path}")
    
    return input_gray, output_rgb

def main():
    parser = argparse.ArgumentParser(description='Colorize grayscale images')
    parser.add_argument('--input', type=str, required=True,
                       help='Path to input grayscale image')
    parser.add_argument('--output', type=str, default='colorized_output.png',
                       help='Path to save output image (optional)')
    parser.add_argument('--model', type=str, default='trained_colorization_model.pth',
                       help='Path to trained model weights')
    
    args = parser.parse_args()
    
    # Initialize model
    model = ColorizationModel()
    
    # Colorize image
    try:
        colorize_image(
            model=model,
            grayscale_img_path=args.input,
            output_path=args.output,
            model_path=args.model
        )
    except Exception as e:
        print(f"Error during inference: {e}")

if __name__ == "__main__":
    main()