import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2
from keras._tf_keras.keras.preprocessing.image import ImageDataGenerator
import random
from config import DATASET_PATH, PROCESSED_PATH, IMAGE_SIZE, BATCH_SIZE
import sys
import torch

from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
import time
import argparse

from src.utils import makeEmptyFile, canBeInt
from multipledispatch import dispatch

def normalize_depth(depth: np.ndarray) -> np.ndarray:
    dmin, dmax = depth.min(), depth.max()
    range_val = max(dmax - dmin, 0.1)
    depth_norm = ((depth - dmin) / range_val).clip(0, 1)
    return (depth_norm * 255).astype(np.uint8)

def adjust_for_resize(depth_8u: np.ndarray) -> np.ndarray:
    if depth_8u.ndim == 3:
        depth_8u = cv2.cvtColor(depth_8u, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(depth_8u, (15, 15), sigmaX=5, sigmaY=5)
    enhanced = cv2.addWeighted(depth_8u, 0.3, blurred, 0.7, 0)
    return enhanced

def resize_depth_map(depth: np.ndarray, target_size: tuple[int, int] = (224, 224)) -> np.ndarray:
    target_h, target_w = target_size
    h, w = depth.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)

    resized = cv2.resize(depth, (new_w, new_h), interpolation=cv2.INTER_AREA)
    padded = np.zeros((target_h, target_w), dtype=np.uint8)

    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    padded[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return padded

def _process_depth(model, image):
    print(image.shape)
    adapted_image = image
    adapted_image = np.transpose(adapted_image, (2, 0, 1))
    adapted_image = np.expand_dims(adapted_image, axis=0)
    
    print(adapted_image.shape)
    
    depth_map = model.infer_image(image)
    depth_8u = normalize_depth(depth_map)
    adjusted = adjust_for_resize(depth_8u)
    return adjusted


def resize_image(file_path: str, resize_size: tuple[int, int], output_path: str = None, keep_aspect_ratio: bool = True):
    image = cv2.imread(file_path)
    if image is None:
        print(f"Warning: Could not load image from {file_path}")
        return None

    if keep_aspect_ratio:
        image = resize_with_padding(image, resize_size)
    else:
        image = cv2.resize(image, resize_size, interpolation=cv2.INTER_LINEAR)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, image)
        return image

    return image


def resize_with_padding(image, target_size, is_mask=False):
    h, w = image.shape[:2]
    size = target_size[0] if isinstance(target_size, tuple) else target_size
    interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    scale = size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    if is_mask and len(resized.shape) == 2:
        resized = np.expand_dims(resized, axis=-1)

    fill_value = 255 if not is_mask else 0
    square_canvas = np.ones((size, size, 3 if not is_mask else 1), dtype=np.uint8) * fill_value
    x_offset, y_offset = (size - new_w) // 2, (size - new_h) // 2
    square_canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return square_canvas


def load_and_preprocess_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Warning: Could not load image from {image_path}")
        return None, None, None

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = resize_with_padding(image, IMAGE_SIZE, is_mask=False)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_gray = clahe.apply(gray)
    image = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)

    mask = improved_segmentation(image)
    mask = resize_with_padding(mask, IMAGE_SIZE, is_mask=True)

    processed_image = image / 255.0

    depth = get_depth(image_path)
    if depth is None:
        return processed_image, mask, None

    if depth.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        depth = resize_with_padding(depth, IMAGE_SIZE, is_mask=True).squeeze()

    return processed_image, mask, depth


@dispatch(np.ndarray)
def improved_segmentation(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    if is_headshot(image):
        gray = cv2.medianBlur(gray, 5)

    adaptive_thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 19, 6
    )
    _, otsu_thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary_mask = cv2.bitwise_or(adaptive_thresh, otsu_thresh)

    binary_mask = refine_contours(binary_mask, min_size=500)
    kernel = np.ones((5, 5), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    if is_headshot(image):
        binary_mask = cv2.erode(binary_mask, kernel, iterations=2)

    final_mask = apply_grabcut(image, binary_mask)
    return cv2.bitwise_not(final_mask)

@dispatch(type(None))
def improved_segmentation(image):
    print("[INFO] Skipping segmentation.")
    return np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)



def get_depth(image: str|np.ndarray, return_floats: bool = False) -> np.ndarray[int|float]:
    if image is None:
        print("[INFO] Skipping depth estimation.")
        return np.zeros(shape=(IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    
    from depth_anything_v2.dpt import DepthAnythingV2
    model = DepthAnythingV2(encoder='vitl')
    model.eval()

    #Move to gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    if type(image) == str: 
        image_path = image
        image = cv2.imread(image)
        
    if image is None:
        print(f"Failed to read {image_path}")
        return None
    
    depth = _process_depth(model, image)
    if return_floats: depth = np.array(depth, dtype=float)
    return depth

def evaluate_depth_map(depth_map, tolerance: int = 20, return_detailed: bool = False, debug: bool = False):
    """
    Analyze the quality of a depth map based on brightness, contrast, and variation.
    
    Returns:
        A dictionary with statistics and a flag if the depth map is "bad".
    """
    depth_map = depth_map.astype(np.float32)  # Ensure numerical stability

    mean_val = np.mean(depth_map)  # Overall brightness
    std_dev = np.std(depth_map)  # Contrast measure
    

    # Determine quality
    is_too_dark = mean_val < 10  # Almost black
    is_too_bright = mean_val > 245  # Almost white
    is_low_contrast = std_dev < tolerance  # Lacks variation

    if debug: print(is_too_bright, is_too_dark, is_low_contrast, std_dev)
    
    is_bad = is_too_dark or is_too_bright or is_low_contrast
    
    if not return_detailed: return is_bad
    
    else: 
        min_val, max_val = np.min(depth_map), np.max(depth_map)  # Value range
        return {"mean": mean_val,
                "std_dev": std_dev,
                "min": min_val,
                "max": max_val,
                "is_too_dark": is_too_dark,
                "is_too_bright": is_too_bright,
                "is_low_contrast": is_low_contrast,
                "is_bad": is_bad}
    

def is_headshot(image):
    h, w = image.shape[:2]
    if h / w > 1.2:
        return True
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    return len(faces) > 0


def refine_contours(mask, min_size=500):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    new_mask = np.zeros_like(mask)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > min_size:
            cv2.drawContours(new_mask, [contour], -1, 255, thickness=cv2.FILLED)
    return new_mask


def apply_grabcut(image, mask):
    mask_gc = np.zeros(image.shape[:2], np.uint8)
    mask_gc[mask > 0] = cv2.GC_PR_FGD
    mask_gc[:, :10] = cv2.GC_BGD
    mask_gc[:, -10:] = cv2.GC_BGD
    mask_gc[:10, :] = cv2.GC_BGD
    mask_gc[-10:, :] = cv2.GC_BGD

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))

    for (x, y, w, h) in faces:
        mask_gc[y:y + h, x:x + w] = cv2.GC_FGD

    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    cv2.grabCut(image, mask_gc, None, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_MASK)

    final_mask = np.where((mask_gc == 2) | (mask_gc == 0), 0, 1).astype("uint8") * 255
    final_mask = cv2.medianBlur(final_mask, 5)
    return final_mask


def load_data(dataset_dir=DATASET_PATH):
    images, masks, depths, labels, filenames = [], [], [], [], []
    class_names = sorted(os.listdir(dataset_dir))

    print(f"Loading dataset from: {dataset_dir}")

    for label in tqdm(class_names, desc="Loading Classes"):
        class_dir = os.path.join(dataset_dir, label)
        if not os.path.isdir(class_dir):
            continue

        for filename in os.listdir(class_dir):
            if filename.lower().endswith((".jpg", ".png")):
                img_path = os.path.join(class_dir, filename)
                image, mask, depth = load_and_preprocess_image(img_path)

                if image is None or mask is None or depth is None:
                    print(f"Skipping corrupted image '{img_path}'")
                    continue

                images.append(image)
                masks.append(mask)
                depths.append(depth)
                labels.append(label)
                filenames.append(filename)

    print(f" Loaded {len(images)} images from {len(class_names)} categories.")
    return {
        "images": images,
        "masks": masks,
        "depths": depths,
        "labels": labels,
        "filenames": filenames,
        "class_names": class_names
    }


def save_processed_images(images, masks, depths, labels, filenames, output_dir=PROCESSED_PATH):
    os.makedirs(output_dir, exist_ok=True)

    if len(images) == 0:
        print("Warning: No images to save.")
        return

    def extract_player_name(filename):
        return os.path.splitext(filename)[0]

    def save_image_variants(i, image, mask, depth, filename, label):
        player_name = extract_player_name(filename)
        class_dir = os.path.join(output_dir, label)
        os.makedirs(class_dir, exist_ok=True)

        cv2.imwrite(os.path.join(class_dir, f"filter_{player_name}.png"), (image * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(class_dir, f"segmask_{player_name}.png"), mask.squeeze(), [cv2.IMWRITE_PNG_COMPRESSION, 9])
        cv2.imwrite(os.path.join(class_dir, f"depth_{player_name}.png"), depth, [cv2.IMWRITE_PNG_COMPRESSION, 9])

    with ThreadPoolExecutor() as executor:
        for i, (image, mask, depth, filename, label) in enumerate(zip(images, masks, depths, filenames, labels)):
            executor.submit(save_image_variants, i, image, mask, depth, filename, label)

    print(f" Successfully saved {len(images)} processed images (with masks and depth maps) in '{output_dir}'")


def processImage(image: str|np.ndarray, 
                 do_resize: bool = True, 
                 target_size: tuple[int, int]= (IMAGE_SIZE, IMAGE_SIZE), 
                 do_rgb: bool = True, 
                 do_mask: bool = False, 
                 do_depth: bool = False, 
                 do_depth_before_resize: bool = True,
                 depth_tolerance: int = 2,
                 do_black_and_white: bool = False, 
                 return_tensor: bool = False, 
                 output_path: bool = None,
                 debug_mode: bool = False) -> np.ndarray|tf.Tensor:
    """FINAL STACKING ORDER: RGB -> Black and white -> mask -> depth

    Args:
        image (str | np.array): _description_
        do_resize (bool, optional): _description_. Defaults to True.
        target_size (tuple[int, int], optional): _description_. Defaults to (IMAGE_SIZE, IMAGE_SIZE).
        do_rgb (bool, optional): _description_. Defaults to True.
        do_mask (bool, optional): _description_. Defaults to False.
        do_depth (bool, optional): _description_. Defaults to False.
        do_depth_before_resize (bool, optional): _description_. Defaults to True.
        do_black_and_white (bool, optional): _description_. Defaults to False.
        return_tensor (bool, optional): _description_. Defaults to True.
        output_path (_type_, optional): _description_. Defaults to None.

    Returns:
        np.array|tf.Tensor: output tensor or ndarray, depending if return_tensor is True or False
    """
    
    
    # Process image depending on if input is ndarray or path
    if type(image) is str:
        if debug_mode: print("Beginning image processing for: ")
        image_path = image
        image_path = os.path.join(DATASET_PATH, image_path)
        
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"Warning: Could not load image from {image_path}")
            return None
        
        if output_path is not None: file_name = os.path.basename(image_path).removesuffix('.png')
    
    elif type(image) is np.ndarray:
        if image.shape[-1] != 3: raise ValueError("Image given does not have 3 channels (is not RGB ready)")
        
        if output_path is not None: 
            
            l = os.listdir(output_path)
            
            l = [string.split('_')[0] for string in l]
            l = [elem for elem in l if canBeInt(elem)]
            l.append(0)
            
            file_name = max(l) + 1
    
    else: raise ValueError("Incorrect type for image passed as an argument.")

    if debug_mode: print("Starting processing")
    
    #Setup debugging
    if debug_mode:
        #plt.ion()
        try_count = 0
        #fig, ax = plt.subplots()
        #plt.show()
    
    #Convert to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if debug_mode: print("Converted to RGB")
    
    #Depth processing if told to do before
    if do_depth and do_depth_before_resize:
        depth = get_depth(image)
        
        if debug_mode: 
            try_count = 0
            #depth_plot = ax.imshow(depth, cmap='gray')

        while evaluate_depth_map(depth, tolerance=depth_tolerance, debug=debug_mode):
            depth = get_depth(image)
            
            if debug_mode: 
                
                # Update the title with the try count
                #ax.set_title(f"depth_debug_{try_count}")
                
                # Update the image data in the plot
                #depth_plot.set_array(depth)  # Update the data of the plot
                
                # Redraw the updated plot
                #fig.canvas.draw()  # Redraw the figure
                #fig.canvas.flush_events()  # Ensure immediate update
                
                print("Bad depth map, retrying")
        
        #Resize depth image
        depth = resize_depth_map(depth, target_size)
        
        if debug_mode: print("Done with depth")

    #Resizing image
    if do_resize:
        if target_size is None:
            raise ValueError("If the image is to be resized, specify the target_size.")
        image = resize_with_padding(image, target_size)
        
        if debug_mode: print("Done resizing Image")


    #Depth processing if not done earlier
    if do_depth and not do_depth_before_resize:
        depth = get_depth(image)
        
        if debug_mode: 
            try_count = 0
            #depth_plot = ax.imshow(depth, cmap='gray')
        
        while evaluate_depth_map(depth, tolerance=depth_tolerance, debug=debug_mode):
            depth = get_depth(image)
            
            if debug_mode: 
                
                # Update the title with the try count
                #ax.set_title(f"depth_debug_{try_count}")
                
                # Update the image data in the plot
                #depth_plot.set_array(depth)  # Update the data of the plot
                
                # Redraw the updated plot
                #fig.canvas.draw()  # Redraw the figure
                #fig.canvas.flush_events()  # Ensure immediate update
                
                print("Bad depth map, retrying")
        if debug_mode: print("Done with depth")
            

    if do_depth is False: depth = None
    
    # Segmentation mask
    if do_mask: 
        mask = improved_segmentation(image)
        if debug_mode: print("Done with mask")
    else: mask = None
    
    if do_black_and_white: 
        black_and_white = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if debug_mode: print("Done with black_and_white")
    else: black_and_white = None
    
    stack_list = []
    channel_list = []
    # Stack:
    if do_rgb: 
        stack_list.append(image)
        channel_list.extend(['R', 'G', 'B'])
        
    if do_black_and_white: 
        stack_list.append(black_and_white)
        channel_list.append('BW')
        
    if do_mask: 
        stack_list.append(mask)
        channel_list.append('M')
        
    if do_depth: 
        stack_list.append(depth)
        channel_list.append('D')
    
    processed_image = np.dstack(stack_list)
    
    if debug_mode: print("Done stacking")
    
    # Save the image
    if output_path:
        if debug_mode: print("Beginning writing to output")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)  # Ensure directory exists
        
        for channel_index in range(processed_image.shape[-1]):
            current_file_name = f'{file_name}_{channel_list[channel_index]}.png'
            
            file_path = os.path.join(output_path, current_file_name) #Get the full file_path
            
            if not os.path.exists(file_path): makeEmptyFile(output_path, current_file_name) #If the file does not exist. make it
            
            single_chanel_processed_image = processed_image[:, :, channel_index]
            
            #print(single_chanel_processed_image.shape)
            
            cv2.imwrite(file_path, single_chanel_processed_image)
        if debug_mode: print("Done writing to output")
    return image if not return_tensor else tf.convert_to_tensor(image)

def processAllInPath(   path: str,
                        output_path: str,
                        do_resize: bool = True, 
                        target_size: tuple[int, int]= (IMAGE_SIZE, IMAGE_SIZE), 
                        do_rgb: bool = True, 
                        do_mask: bool = False, 
                        do_depth: bool = False, 
                        do_depth_before_resize: bool = True,
                        depth_tolerance: int = 2,
                        do_black_and_white: bool = False, 
                        debug_mode: bool = True
                        ):
    
    for folder_name in os.listdir(path):
        output_folder_path = os.path.join(output_path, folder_name)
        
        if not os.path.exists(output_folder_path): os.makedirs(output_folder_path) #Ensure directory exists
        if debug_mode: print("Currently on folder: ", folder_name)
        
        for img_path in os.listdir(os.path.join(path, folder_name)):
            if debug_mode: print("Currently on Image: ", img_path)
            
            img_path = os.path.join(path, folder_name, img_path)
            processImage(  img_path,
                            output_path=output_folder_path,
                            do_black_and_white=do_black_and_white,
                            do_depth=do_depth,
                            do_depth_before_resize=do_depth_before_resize,
                            debug_mode=debug_mode,
                            do_mask=do_mask,
                            do_resize=do_resize,
                            target_size=target_size,
                            do_rgb=do_rgb,
                            depth_tolerance=depth_tolerance)
    pass
                     



def main():
    parser = argparse.ArgumentParser(description="Process and visualize a football dataset.")
    parser.add_argument("--dataset", type=str, default=DATASET_PATH, help="Path to the dataset directory.")
    parser.add_argument("--output", type=str, default=PROCESSED_PATH, help="Path to save processed images.")
    parser.add_argument("--no-display", action="store_true", help="Disable image display.")
    args = parser.parse_args()

    print("\n Loading test dataset...")
    start_time = time.time()

    dataset = load_data(args.dataset)
    images, masks, depths, labels, filenames, class_names = (
        dataset["images"], dataset["masks"], dataset["depths"],
        dataset["labels"], dataset["filenames"], dataset["class_names"]
    )

    print("\n Saving processed images...")
    save_processed_images(images, masks, depths, labels, filenames, args.output)

    elapsed_time = time.time() - start_time
    print(f"\n Processing completed in {elapsed_time:.2f} seconds.")


if __name__ == "__main__":
    main()
    
    
