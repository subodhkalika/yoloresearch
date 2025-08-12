import cv2
from ultralytics import YOLO
import os

# Import enhancement functions from your custom package
from image_enhancements.dehaze import dehaze
from image_enhancements.derain import derain
from image_enhancements.desnow import desnow

def main():
    """
    Main function to load an image, apply chosen enhancement, and perform YOLO object detection.
    """
    # Load a pretrained YOLOv8 model
    # 'yolov8n.pt' is the nano model, good for quick testing.
    # For better accuracy, consider 'yolov8s.pt' (small), 'yolov8m.pt' (medium), etc.
    # The model will be downloaded automatically if not present.
    model = YOLO('yolov8n.pt') 

    # --- Configuration ---
    # Define the path to your test images. Create an 'images' folder in your project root.
    image_folder = 'images' 
    
    # Example images (place these in the 'images' folder)
    # You'll need to provide these test images yourself.
    # For example, download a hazy, rainy, and snowy image from the internet.
    hazy_image_name = 'hazy_street.jpg' 
    # rainy_image_name = 'rainy_day.jpg'
    # snowy_image_name = 'snowy_scene.jpg'
    # clear_image_name = 'clear_day.jpg'

    # Dictionary mapping weather conditions to their respective enhancement functions
    enhancement_functions = {
        'haze': dehaze,
        'rain': derain,
        'snow': desnow,
    }

    # --- Process only the dehaze case initially ---
    # You can uncomment other cases later if needed
    test_cases = [
        (os.path.join(image_folder, hazy_image_name), 'haze'),
        # (os.path.join(image_folder, rainy_image_name), 'rain'),
        # (os.path.join(image_folder, snowy_image_name), 'snow'),
        # (os.path.join(image_folder, clear_image_name), "none") # Example for no enhancement
    ]

    for image_path, weather_condition in test_cases:
        print(f"\nProcessing: {image_path} (Weather: {weather_condition})")
        
        # Check if the image file exists
        if not os.path.exists(image_path):
            print(f"Error: Image file not found at {image_path}. Please place your test images in the '{image_folder}' directory.")
            continue

        # 1. Load the original image
        original_image = cv2.imread(image_path)
        if original_image is None:
            print(f"Error: Could not read image at {image_path}. Skipping.")
            continue

        # --- Compare detection BEFORE enhancement ---
        print("\n--- Running YOLO on ORIGINAL image (before enhancement) ---")
        results_original = model(original_image, verbose=False)
        for r_orig in results_original:
            annotated_original_image = r_orig.plot()
            annotated_original_image = cv2.cvtColor(annotated_original_image, cv2.COLOR_RGB2BGR)
            cv2.imshow(f'YOLOv8 Detection - ORIGINAL ({os.path.basename(image_path)})', annotated_original_image)
            cv2.waitKey(100) # Short wait to ensure window appears


        # 2. Apply enhancement based on weather condition
        enhanced_image = original_image.copy() # Start with a copy
        applied_enhancement = "None"

        if weather_condition in enhancement_functions:
            try:
                # Call the specific enhancement function
                enhanced_image = enhancement_functions[weather_condition](original_image)
                applied_enhancement = weather_condition
                print(f"Applied {weather_condition} enhancement.")
            except Exception as e:
                print(f"Error applying {weather_condition} enhancement: {e}. Using original image for enhanced display.")
                # If enhancement fails, still show a second window, but it will be the original image
                enhanced_image = original_image 
        else:
            print("No specific enhancement requested or available for this weather condition. Using original image.")

        # Display the original and enhanced images (for comparison, without detections)
        # These are separate from the detection result windows.
        cv2.imshow(f'Original (No Detections) - {os.path.basename(image_path)}', original_image)
        cv2.imshow(f'Enhanced ({applied_enhancement}) (No Detections) - {os.path.basename(image_path)}', enhanced_image)
        cv2.waitKey(100) # Give some time for images to display


        # 3. Perform object detection on the enhanced image
        print(f"\n--- Running YOLO on ENHANCED ({applied_enhancement}) image ---")
        results_enhanced = model(enhanced_image, verbose=False) 

        # 4. Process and display the results from enhanced image
        for r_enhanced in results_enhanced:
            # r.plot() draws bounding boxes and labels on the image
            # It returns an RGB image, convert to BGR for OpenCV display
            annotated_enhanced_image = r_enhanced.plot() 
            annotated_enhanced_image = cv2.cvtColor(annotated_enhanced_image, cv2.COLOR_RGB2BGR)
            
            # Display the YOLO detection results on the enhanced image
            cv2.imshow(f'YOLOv8 Detection - ENHANCED ({applied_enhancement}) ({os.path.basename(image_path)})', annotated_enhanced_image)
            cv2.waitKey(0) # Wait indefinitely until a key is pressed to close the window for this image


    cv2.destroyAllWindows() # Close all OpenCV windows after processing all images

if __name__ == '__main__':
    main()

