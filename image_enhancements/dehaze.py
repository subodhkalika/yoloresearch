import cv2
import numpy as np

def dehaze(image_array):
    """
    Applies the Dark Channel Prior (DCP) algorithm to dehaze an image.

    Args:
        image_array (np.array): The input image as a NumPy array (BGR format).

    Returns:
        np.array: The dehazed image as a NumPy array (BGR format).
    """
    img = image_array.astype('float64') / 255.0

    # Calculate the dark channel
    min_channel = np.min(img, axis=2)

    # Estimate atmospheric light by taking the brightest point in the dark channel
    # This is a simplification; more robust methods exist.
    (h, w) = min_channel.shape
    # Flatten the dark channel and get indices of the top 0.1% brightest pixels
    flat_min_channel = min_channel.flatten()
    indices = np.argsort(flat_min_channel)[::-1][:int(h * w * 0.001)]
    # Get the atmospheric light from the original image at these brightest points
    atm_light = np.mean(img.reshape(-1, 3)[indices], axis=0)
    
    # Clip atmospheric light values to avoid division by zero or very small numbers
    # This prevents potential artifacts in very dark or uniform regions
    atm_light = np.clip(atm_light, 0.1, 1.0) 

    # Estimate the transmission map
    # 0.95 is a common empirical parameter
    transmission = 1 - 0.95 * (min_channel / atm_light.max()) # Use max for stable division

    # Ensure transmission map doesn't have zero values to prevent division by zero
    transmission[transmission < 0.1] = 0.1 # Clip minimum transmission to 0.1

    # Recover the dehazed image using the atmospheric scattering model
    dehazed_image = np.zeros_like(img)
    for i in range(3):
        # The formula for image recovery: J = (I - A) / T + A
        # Where J is the clear image, I is the hazy image, A is atmospheric light, T is transmission
        dehazed_image[:, :, i] = (img[:, :, i] - atm_light[i]) / transmission + atm_light[i]
        
    # Clip values to [0, 1] to ensure valid image pixel range
    dehazed_image = np.clip(dehazed_image, 0, 1)

    return (dehazed_image * 255).astype(np.uint8)