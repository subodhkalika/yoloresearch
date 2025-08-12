import cv2
import numpy as np

def derain(image_array):
    """
    Applies a bilateral filter for basic deraining.
    This method works by smoothing the image while preserving edges,
    which can help to reduce the visibility of rain streaks.

    Args:
        image_array (np.array): The input image as a NumPy array (BGR format).

    Returns:
        np.array: The derained image as a NumPy array (BGR format).
    """
    # d: Diameter of each pixel neighborhood that is used during filtering.
    #    If it is non-positive, it is computed from sigmaSpace.
    # sigmaColor: Filter sigma in the color space. A larger value means
    #             that farther colors within the pixel neighborhood (see sigmaSpace)
    #             will be mixed together, resulting in larger areas of semi-equal color.
    # sigmaSpace: Filter sigma in the coordinate space. A larger value means
    #             that farther pixels will influence each other as long as their
    #             colors are close enough (see sigmaColor).
    derained_image = cv2.bilateralFilter(image_array, d=9, sigmaColor=75, sigmaSpace=75)
    return derained_image
