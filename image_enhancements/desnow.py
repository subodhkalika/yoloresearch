import cv2
import numpy as np

def desnow(image_array):
    """
    Attempts to remove snow from an image using color thresholding and inpainting.
    This method identifies white/bright regions likely to be snow and
    then fills them in using surrounding pixel data.

    Args:
        image_array (np.array): The input image as a NumPy array (BGR format).

    Returns:
        np.array: The desnowed image as a NumPy array (BGR format).
    """
    # Convert to HSV color space for better color-based segmentation
    hsv = cv2.cvtColor(image_array, cv2.COLOR_BGR2HSV)
    
    # Define a broad range for white/bright colors that typically represent snow
    # Hue (0-180), Saturation (0-255), Value (0-255)
    # Low saturation ensures we target white/grey snow, not colorful objects
    # High value ensures we target bright regions
    lower_white = np.array([0, 0, 180])  # Adjust these values based on snow appearance
    upper_white = np.array([255, 30, 255]) # Max hue, low saturation, max value

    # Create a mask where white/bright pixels (potential snow) are identified
    mask = cv2.inRange(hsv, lower_white, upper_white)
    
    # Perform morphological operations to refine the mask (optional, but can improve results)
    # Dilate to connect small snow specks, then erode to remove noise
    kernel = np.ones((3,3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)
    mask = cv2.erode(mask, kernel, iterations=1)

    # Use inpainting to "remove" the snow. INPAINT_TELEA is generally good for large areas.
    # The mask defines the areas to be inpainted.
    desnowed_image = cv2.inpaint(image_array, mask, 3, cv2.INPAINT_TELEA)
    return desnowed_image
