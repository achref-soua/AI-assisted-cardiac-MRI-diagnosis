import os
import numpy as np
import cv2
import nibabel as nib

def normalize_image(image):
    mean = np.mean(image)
    std = np.std(image)
    image_normalized = (image - mean) / std
    return image_normalized

def load_data(subject_folder, mritype, img_shape=(128, 128), channel=0, channels=10):
    if mritype == "ED":
        image = nib.load(os.path.join(subject_folder, f'{os.path.basename(subject_folder)}_ED.nii')).get_fdata()
        seg = nib.load(os.path.join(subject_folder, f'{os.path.basename(subject_folder)}_ED_seg.nii')).get_fdata()

    elif mritype == "ES":
        image = nib.load(os.path.join(subject_folder, f'{os.path.basename(subject_folder)}_ES.nii')).get_fdata()
        seg = nib.load(os.path.join(subject_folder, f'{os.path.basename(subject_folder)}_ES_seg.nii')).get_fdata()

    if image.shape[-1] < channels:
        image = np.pad(image, [(0, 0)] * (image.ndim - 1) + [(0, channels - image.shape[-1])], mode='constant')
    if seg.shape[-1] < channels:
        seg = np.pad(seg, [(0, 0)] * (seg.ndim - 1) + [(0, channels - seg.shape[-1])], mode='constant')

    image = cv2.resize(image, img_shape, interpolation=cv2.INTER_CUBIC)
    seg = cv2.resize(seg, img_shape, interpolation=cv2.INTER_CUBIC)

    image = normalize_image(image)

    return image[:, :, channel], seg[:, :, channel]