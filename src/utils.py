# Utility functions
import tensorflow as tf 
import os 
from typing import Tuple
from numpy import random
import cv2
import numpy as np
from keras.src.activations.activations import softmax
from collections import defaultdict
import shutil
from tqdm import tqdm
from src.model import Model
from datetime import datetime
from config import DATASET_PATH, VAL_DIR

def canBeInt(x):
    try: 
        int(x)
        return True
    except:
        return



def sort_by_id(path):
    id_order = {"R": 0, "G": 1, "B": 2, "BW": 3, "M": 4, "D": 5}
    id_type = path.split("_")[-1].split(".")[0]  # Extract ID type
    return id_order.get(id_type, float("inf"))  # Default to inf if not found

def separateProcessedImagesList(l: list[str]) -> list[list[str]]:
    """
    Takes in a list of file names. Separates the file names with the same name up until '_{any}.png'
    
    """
    groups = defaultdict(list)

    for path in l:
        prefix = "_".join(path.split("_")[:-1])  # Everything except the last part (ID type + ".png")
        groups[prefix].append(path)

    
    return [sorted(group, key=sort_by_id) for group in groups.values()]

def getStackedArraysSeparatedProcessedImagesList(l: list[list[str]], return_tensors = False) -> list[np.ndarray]:
    output = []
    for img_list in l:
        
        img_paths = [os.path.join(DATASET_PATH, img_path) for img_path in img_list]
        
        tensors = getTensorList(img_paths)
        arrays = [tensor.numpy() for tensor in tensors]
        
        output.append(np.dstack(arrays))
    
    if return_tensors: output = [tf.convert_to_tensor(elem) for elem in output]
    
    return output
    

#Combine arrays of data into a single array
def combineData(*args: list[np.ndarray]) -> np.ndarray:
    """Combines all numpy arrays given to it

    Parameters:
        *args (np.ndarray): Simply pass the arrays as simple parameters, order is preserved for the returned array. All arguments passed to the function must be numpy arrays, and all will be combined along the last axis.
    
    Returns:
        np.ndarray: combined array
    """
    return np.concatenate(args, axis=-1)


# Quick function for checking if the directory exists
def check_directory(directory):
  if not os.path.exists(directory):
    os.makedirs(directory)

def shuffle_paired(x: tuple|list, y: tuple|list) -> tuple[tuple, tuple]:
    paired = list(zip(x, y))

    # Shuffle the pairs
    random.shuffle(paired)

    # Unzip back into two tuples
    x_shuffled, y_shuffled = zip(*paired)

    return (tuple(x_shuffled), tuple(y_shuffled))

def getInputShape(x: tf.Tensor) -> tuple[int]:
    """Returns the correct input shape to feed into the network based on your x tensor

    Args:
        x (tf.Tensor): Input tensor

    Returns:
        tuple[int]: proper input_shape
    """
    return tuple(x.shape[1:])

def resize_image(image: np.ndarray, resize_size: tuple[int, int], output_path: str = None) -> None|np.ndarray:
    """
    Resizes the image at file_path to the specified resize_size and saves it to output_path.
    If output_path is not provided, it will instead return the resized image as a numpy array.
    
    :param image (np.ndarray): Image to resize
    :param resize_size: Tuple of the new size of the image
    :param output_path: Path to save the resized image. If None, the function will return the
    :return: None if output_path is provided, otherwise the resized image as a numpy array
    """

    # Resize the image
    resized_image = cv2.resize(image, resize_size)

    # Determine the output path. If not given, return the resized image
    if output_path is None:
        return resized_image

    # Ensure the output directory exists
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Save the resized image
    cv2.imwrite(output_path, resized_image)


def resize_with_padding(image, target_size, is_mask=False):
    """
    Resizes an image or mask while maintaining aspect ratio and making it square (1:1).
    
    :param image: Input image (NumPy array).
    :param target_size: Target size (either int or tuple).
    :param is_mask: If True, applies nearest-neighbor interpolation and single-channel output.
    :return: Resized image with padding.
    """
    h, w = image.shape[:2]
    size = target_size[0] if isinstance(target_size, tuple) else target_size

    # Use adaptive interpolation (preserves details better)
    interpolation = cv2.INTER_NEAREST if is_mask else (cv2.INTER_CUBIC if max(w, h) < size else cv2.INTER_AREA)

    # Resize while keeping aspect ratio
    scale = size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    # Ensure correct number of channels for masks
    if is_mask and len(resized.shape) == 2:
        resized = np.expand_dims(resized, axis=-1)

    # Create a square canvas
    fill_value = 255 if not is_mask else 0
    channels = 1 if is_mask else 3
    square_canvas = np.ones((size, size, channels), dtype=np.uint8) * fill_value

    # Compute centering offsets
    x_offset, y_offset = (size - new_w) // 2, (size - new_h) // 2
    square_canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return square_canvas

def resize_with_padding_from_path(file_path: str, output_path: str, target_size: tuple[int, int] = (224, 224), is_mask=False):
    """
    Resizes an image or mask while maintaining aspect ratio and making it square (1:1).
    
    :param image: Input image (NumPy array).
    :param target_size: Target size (either int or tuple).
    :param is_mask: If True, applies nearest-neighbor interpolation and single-channel output.
    :return: Resized image with padding.
    """
    image = cv2.imread(file_path)
    if image is None:
        print(f"Warning: Image not found at {file_path}")
        return
    
    h, w = image.shape[:2]
    size = target_size[0] if isinstance(target_size, tuple) else target_size

    # Use adaptive interpolation (preserves details better)
    interpolation = cv2.INTER_NEAREST if is_mask else (cv2.INTER_CUBIC if max(w, h) < size else cv2.INTER_AREA)

    # Resize while keeping aspect ratio
    scale = size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    # Ensure correct number of channels for masks
    if is_mask and len(resized.shape) == 2:
        resized = np.expand_dims(resized, axis=-1)

    # Create a square canvas
    fill_value = 255 if not is_mask else 0
    channels = 1 if is_mask else 3
    square_canvas = np.ones((size, size, channels), dtype=np.uint8) * fill_value

    # Compute centering offsets
    x_offset, y_offset = (size - new_w) // 2, (size - new_h) // 2
    square_canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    
    # Ensure the output directory exists
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Save the resized image
    cv2.imwrite(output_path, square_canvas)
    

def resize_image_from_path(file_path: str, resize_size: tuple[int, int], output_path: str = None) -> None|np.ndarray:
    """
    Resizes the image at file_path to the specified resize_size and saves it to output_path.
    If output_path is not provided, it will instead return the resized image as a numpy array.
    
    :param file_path: Path to the image to resize
    :param resize_size: Tuple of the new size of the image
    :param output_path: Path to save the resized image. If None, the function will return the
    :return: None if output_path is provided, otherwise the resized image as a numpy array
    """
    # Read the image
    image = cv2.imread(file_path)
    if image is None:
        print(f"Warning: Image not found at {file_path}")
        return

    # Resize the image
    resized_image = cv2.resize(image, resize_size)

    # Determine the output path. If not given, return the resized image
    if output_path is None:
        return resized_image

    # Ensure the output directory exists
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Save the resized image
    cv2.imwrite(output_path, resized_image)

def getImageTensor(img_path: str) -> tf.Tensor:
    """
    Beware, a network will probably need to have an activation layer first to turn uint8 into floats
    
    :param img_path: Path to the image
    :return: Tensor of the image
    """
    if checkHiddenFile(img_path): return
    
    read_file = tf.io.read_file(img_path)
    return tf.io.decode_image(read_file, dtype=tf.dtypes.uint8, name=None)

def checkHiddenFile(file_path: str) -> bool:
    file_name = os.path.basename(file_path)
    if file_name.startswith("."):
        return True
    else: return False
    
def normalizeImageTensor(img_tensor: tf.Tensor, activation_function=softmax) -> tf.Tensor:
    """
    Normalizes the image tensor to values between 0 and 1 using an activation function
    Parameters:
        img_tensor (tf.Tensor): The image tensor to normalize
        activation_function (function(x) -> f(x)): The activation function to use for normalization, default (and sufficient) is softmax (in this case taken from keras)
    Returns:
        tf.Tensor: The normalized image
    """
    return activation_function(tf.cast(img_tensor, tf.float32))

def readyTensor(img_tensor: tf.Tensor, normalize=False) -> tf.Tensor:
    """When you have an image tensor of shape (height, width, channels), this function expands the dimensions to (1, height, width, channels)
    By default, does not normalize

    Args:
        img_tensor (tf.Tensor): input tensor to be readied for the model

    Returns:
        tf.Tensor: output tensor with shape (1, *img_tensor.shape)
    """
    return tf.expand_dims(img_tensor, axis=0) if normalize is False else tf.expand_dims(normalizeImageTensor(img_tensor), axis=0)

def getReadyImageTensor(img_path: str) -> tf.Tensor:
    """Returns a tensor of the image at img_path ready to be fed into the model. Use this for safe testing

    Args:
        img_path (str): _description_

    Returns:
        tf.Tensor: _description_
    """
    return readyTensor(getImageTensor(img_path), normalize=True)

def getImgPaths(folder_path: str) -> tuple[str]:
    """
    Returns a tuple of all the image paths in the folder
    
    :param folder_path: Path to the folder containing the images
    :return: Tuple of image paths
    """
    l = [f"{folder_path}/{img_path}" for img_path in os.listdir(folder_path) if not checkHiddenFile(img_path)]
    return tuple(l)


def getTensorList(img_paths: tuple[str]) -> tuple[tf.Tensor]:
    """
    Returns a list of tensors, one for each image_path in image_paths
    
    :param img_paths: Tuple of image paths
    :return: Tuple of tensors
    """
    return tuple([getImageTensor(img_path) for img_path in img_paths])


def getStackedTensorFromFolder(folder_path: str) -> tf.Tensor:
    
    """
    Returns a big tensor of all the images in the folder
    
    :param folder_path: Path to the folder containing the images
    
    :return: Stacked tensor of all the images in the folder
    """
    return tf.stack(getTensorList(getImgPaths(folder_path)))


def getDataFromFolder(folder_path: str, labels: list[str], is_processed_dataset: bool = True) -> Tuple[tf.Tensor, Tuple[str]]:
    """
    Will go through every file in the folder, and construct a tuple of:
    The stacked tensor (x_data), and a tuple of labels (y_data)
    This will essentialy create y_data that only has 1 label, so this function is unsuitable for multi-label classification
    
    :param folder_path: Path to the folder containing the images
    
    :param labels: A list of labels for the images in the folder. The same labels will be applied to all the images.
    
    :return: A tuple (x_data, y_data) where x_data is a tensor of all the images, and y_data is a tuple of labels
    """
    #print("Currently on folder: ", folder_path) #Debugging
    if not is_processed_dataset:
        img_paths = getImgPaths(folder_path)
        print(img_paths)
        
        tensor_list = [None for i in range(len(img_paths))]
        label_list = [labels.copy() for i in range(len(img_paths))]
        
        for img_path_index in range(len(img_paths)):
            img_path = img_paths[img_path_index]

            tensor = getImageTensor(img_path)
            if tensor is not None:
                tensor_list[img_path_index] = tensor
            else:
                pass
                #print("Dealt with hidden file")
                
        #Ensure none are None
        tensor_list = [elem for elem in tensor_list if elem is not None]
        
        #print("Done with folder: ", folder_path) #Debugging
        return (tf.stack(tensor_list), tuple(label_list))
    
    if is_processed_dataset:
        img_paths = getImgPaths(folder_path)
        
        separated_img_paths = separateProcessedImagesList(img_paths)
        
        tensor_list = getStackedArraysSeparatedProcessedImagesList(separated_img_paths, return_tensors=True)
        
        #Ensure no tensors are None
        tensor_list = [elem for elem in tensor_list if elem is not None]
        
        label_list = [labels.copy() for i in range(len(tensor_list))]
        
        return (tf.stack(tensor_list), tuple(label_list))


def getAllDataFromPath(path: str) -> Tuple[tf.Tensor, Tuple[str]]:
    """
    :param path: Path to the folder containing the folders with the images
    :param y_is_tuple: If false, the y_data will be a tuple of labels, otherwise it will be a tensor
    
    :return: A tuple (x_data, y_data) where x_data is a tensor of all the images, and y_data is a tuple of labels
    
    """
    data_list = [getDataFromFolder(f"{path}/{folder_name}", [folder_name]) for folder_name in os.listdir(path)]
    
    tensor_list = [data[0] for data in data_list]
    label_list = [data[1] for data in data_list]
    
    tensor = tf.concat(tensor_list, axis=0)
    label_tuple = sum(label_list, ()) #Flatten list of tuples into just a tuple
    
    
    return (tensor, label_tuple)
    
def getAllTensorDataFromPath(path: str, cast_to_floats: bool = False, shuffle: bool = False, is_processed_dataset: bool = True) -> Tuple[tf.Tensor, tf.Tensor]: 
    """
    :param path: Path to the folder containing the folders with the images
    'param cast_to_floats: If true, the x_data tensor will be cast to floats before returning.
    
    :return: A tuple (x_data, y_data) where x_data is a tensor of all the images, and y_data is a tensor of expected network outputs per image.
    """
    data_list = [getDataFromFolder(f"{path}/{folder_name}", [folder_name], is_processed_dataset) for folder_name in os.listdir(path) if not checkHiddenFile(folder_name)]
    
    #Unpack the data_list
    tensors = [data[0] for data in data_list] #Get list of tensors
    tensors = tuple([tf.cast(tensor, tf.float32) for tensor in tensors])  #Cast to floats early as an easy fix to a problem I don't know how to handle
    labels = tuple([data[1] for data in data_list]) #Get list of labels
    
    labels = sum(labels, ()) #Flatten list of tuples into just a tuple
    
    if shuffle: raise Exception("Couldn't get shuffle to work well. fit() has a shuffle parameter that works, as well as validation capabilities already")
    
    
    x_tensor = tf.concat(tensors, axis=0) #Get x_data
    
    y_tensor = convertClassesToTensor(labels, getClassesFromPath(path)) #Get y_data
    
    if cast_to_floats: x_tensor = tf.cast(x_tensor, tf.float32) #Cast to floats if specified
    
    return (x_tensor, y_tensor)

def makeEmptyFile(path: str, file_name: str) -> None:
    """
    Creates an empty file at path/file_name
    
    :param path: Path to the folder where the file should be created
    :param file_name: Name of the file
    """
    open(f"{path}/{file_name}", "a").close()
        

def resizeAllInFolder(folder_path: str, new_path: str, new_img_size: Tuple[int, int], with_padding: bool = True) -> None:
    """
    Resizes all images in a folder to new_img_size, and saves them in new_path
    If the file doesn't exist in the new folder, it will be created.
    If the file already exists, it will be overwritten.
    
    Warning: This is essentially meant to be used for a folder structure like this (in our case, individual_categories):
    
    path\n
    -img1\n
    -img2\n
    -...\n
    
    :param folder_path: Path to the folder containing the images
    :param new_path: Path to the folder where the resized images should be saved
    :param new_img_size: Tuple of the new size of the images
    """
    img_names = os.listdir(folder_path)
    existing_img_names = os.listdir(new_path)
    
    for img_name in img_names:
        #If the file doesn't exist in the new folder, create it
        if img_name not in existing_img_names:
            makeEmptyFile(new_path, img_name)
        
        #Resize the image
        if with_padding: resize_with_padding_from_path(f"{folder_path}/{img_name}", f"{new_path}/{img_name}", new_img_size)
        else: resize_image_from_path(f"{folder_path}/{img_name}", new_img_size, output_path=f"{new_path}/{img_name}")
        
def resizeAllInPath(path: str, new_path: str, new_img_size: Tuple[int, int], with_padding: bool = True) -> None:
    """
    Resizes all images in all folders in a path to new_img_size, and saves them in folders in new_path, in the same format.
    If a file doesn't exist in the new folder, it will be created.
    If a file with the name in path already exists in new_path, it will be overwritten.
    If a folder doesn't exist in the new folder, it will be created.
    
    Warning: This is essentially meant to be used for a folder structure like this (in our case, individual_categories):
    
    path\n
    -folder1\n
    --img1\n
    --img2\n
    --...\n
    -folder2\n
    --img1\n
    --img2\n
    --...\n
    -folder...\n
    
    :param path: path to folder containing the folders containing the images
    :param new_path: path to folder with folders where the resized images should be saved
    :param new_img_size: Tuple of the new size of the images
    """
    print(f"Resizing all images in {path} to {new_img_size} and saving them in {new_path}")
    path_folders = os.listdir(path)
    new_path_folders = os.listdir(new_path)
    
    for folder_name in os.listdir(path):
        #First, create the folder if it does not exist.
        if folder_name not in new_path_folders:
            print("Creating folder: ", folder_name)
            os.makedirs(f"{new_path}/{folder_name}")
            
        else: print("Existing folder: ", folder_name, " found."),
        
        #Run the resizing function on the folder per usual, appending the folders.
        print("Resizing images in folder: ", folder_name)
        resizeAllInFolder(f"{path}/{folder_name}", f"{new_path}/{folder_name}", new_img_size, with_padding=with_padding)
    
    print("Done resizing images")

def getClassesFromPath(path: str) -> tuple[str]:
    """
    Returns a tuple of all the folder names in the path
    
    :param path: Path to the folder containing the folders
    :return: Tuple of folder names
    """
    l = [*os.listdir(path)]
    l = [elem for elem in l if not checkHiddenFile(os.path.join(path, elem))]
    return tuple(l)

def convertClassesToTensor(input: Tuple[list[str]], class_list: tuple[str]|list[str]) -> tf.Tensor:
    """
    Converts a tuple of classes to a tuple of tensors.
    Turns a list of classes into a valid y_train tensor.
    WARNING: This function currently only supports single-label classification.
    AKA len(input[i]) must be 1 for all i
    
    :param input: Tuple of classes, one per data point
    :param class_list: Tuple or list of all the classes
    :return: Tuple of tensors, one per data point
    """
    #Clean input
    input = tuple([elem for elem in input if elem is not None])
    
    #First, get number of classes
    num_classes = len(class_list)
    num_data_points = len(input)
    
    #Create a map of classes to indexes
    class_index_map = {}
    for i in range(num_classes):
        class_index_map[class_list[i]] = i
    
    
    zeroes_tensor = tf.zeros((num_data_points, num_classes)) #Create a tensor of zeroes
    tensor = tf.Variable(zeroes_tensor) #Make it mutable
    for data_index in range(num_data_points):
        current_class: str = input[data_index][0] #Get the class of the current data point
        
        class_index = class_index_map.get(current_class, None) #First, get the right index from the map
        if class_index is None: raise ValueError(f"Class {input[data_index]} not found in class_list") #Check the index is valid
        
        #Update tensor
        tensor = tf.tensor_scatter_nd_update(tensor, [[data_index, class_index]], [1])

    return tensor

def shuffleTensor(x: tf.Tensor) -> tf.Tensor:
    """Returns a tensor that has been shuffled across the first dimension (usually batchsize)

    Args:
        x (tf.Tensor): The tensor to be shuffled

    Returns:
        tf.Tensor: shuffled tensor with shape = x.shape
    """
    return tf.random.shuffle(x)

def pullFromTensor(input: tf.Tensor, count: int) -> tuple[tf.Tensor, tf.Tensor]:
    """Pulls the first count elements from the input. Returns a tuple of the pulled elements, and the leftover elements

    Args:
        input (tf.Tensor): input tensor to pull from.
        count (int): number of elements to pull out.

    Returns:
        tuple[tf.Tensor, tf.Tensor]: output[0] is the pulled elements with shape (count, *input.shape[1:]), output[1] is the leftover elements.
    """
    return (input[:count], input[count:])

def load_validation_data(filename_prefix: str):
    val_data_x, val_data_y = None, None
    try:
        # loading data
        val_data_x, val_data_y = np.load(f"{filename_prefix}_x.npy"), np.load(f"{filename_prefix}_y.npy")
    except FileNotFoundError as e:
        print("Incorrect filename given.", e, sep="\n")
    return val_data_x, val_data_y


def save_validation_data(validation_data: tuple[tf.Tensor, tf.Tensor], output_path:str=VAL_DIR, debug_mode=False):
    val_data_x, val_data_y = validation_data

    # numpy conversion if necessary
    val_data_x = val_data_x.numpy() if hasattr(val_data_x, 'numpy') else val_data_x
    val_data_y = val_data_y.numpy() if hasattr(val_data_y, 'numpy') else val_data_y

    # output filenames
    output_filename_prefix = output_path + "/validation_data_" + str(datetime.now().strftime("%Y-%m-%d-%H-%M"))
    output_filename_x, output_filename_y = f"{output_filename_prefix}_x.npy", f"{output_filename_prefix}_y.npy"
    
    #saving
    np.save(output_filename_x, val_data_x)
    np.save(output_filename_y, val_data_y)
    if debug_mode:
        print(f"Validation data saved as {output_filename_x}, {output_filename_y}")


def organize_images(model: Model, input_dir=DATASET_PATH, output_dir="classified_by_model"):
    """
    Organizes original images into folders based on model predictions.

    Args:
        model (Model): Trained model instance with a valid class_list.
        input_dir (str): Path to original unprocessed dataset.
        output_dir (str): Path to save predicted folders.
    """
    if not model.class_list:
        raise ValueError("Model does not have class_list set. Please set model.class_list before calling this function.")

    os.makedirs(output_dir, exist_ok=True)
    class_folders = sorted(os.listdir(input_dir))

    print(f"🔍 Classifying and organizing images from '{input_dir}' into '{output_dir}'...")

    for folder in tqdm(class_folders, desc="Predicting Classes"):
        class_path = os.path.join(input_dir, folder)
        if not os.path.isdir(class_path):
            continue

        for filename in os.listdir(class_path):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                src_path = os.path.join(class_path, filename)
                try:
                    predicted_class = model.classify(src_path)
                    predicted_dir = os.path.join(output_dir, predicted_class)
                    os.makedirs(predicted_dir, exist_ok=True)
                    shutil.copy2(src_path, os.path.join(predicted_dir, filename))
                except Exception as e:
                    print(f" Error classifying {src_path}: {e}")

    print(f"\n Images organized by predicted class in: {output_dir}")
