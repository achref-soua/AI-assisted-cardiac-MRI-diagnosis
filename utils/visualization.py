import numpy as np
import cv2

def superpose_seg(image, left_ventricle_segmentation):

    # Scale the input image to a range of 0-255
    normalized_image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)

    # Convert the scaled image to an 8-bit unsigned integer image
    image = cv2.convertScaleAbs(normalized_image)

    # Convert the grayscale image to a 3-channel color image
    img_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # Create color maps for each class
    class1_color = [0, 0, 255] # blue
    class2_color = [0, 255, 0] # green
    class3_color = [255, 0, 0] # red

    # Create a blank image with the same size and type as the original image
    result = np.zeros_like(img_color)

    # Apply color maps to the corresponding classes in the segmentation mask
    result[left_ventricle_segmentation[:,:,1] > 0.01] = class1_color
    result[left_ventricle_segmentation[:,:,2] > 0.01] = class2_color
    result[left_ventricle_segmentation[:,:,3] > 0.01] = class3_color

    # Overlay the colored mask on the original image
    alpha = 0.5
    overlay = cv2.addWeighted(img_color, 1-alpha, result, alpha, 0)
    
    return overlay