# Training Pipeline

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model import Model
from src.utils import check_directory, getClassesFromPath, getAllTensorDataFromPath, getInputShape, save_validation_data


import tensorflow as tf
import numpy as np
from keras._tf_keras.keras.preprocessing.image import ImageDataGenerator
from keras._tf_keras.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from keras._tf_keras.keras.optimizers import Adam, Optimizer, SGD
from keras._tf_keras.keras import layers
from keras._tf_keras.keras.metrics import BinaryAccuracy, Accuracy, Metric
from tensorflow._api.v2.data import Dataset

from keras import layers

from config import DATASET_PATH, MODEL_SAVE_PATH, PROCESSED_PATH

from keras._tf_keras.keras.backend import clear_session
import gc


class Trainer:
      
    def __init__(self, dataset_dir :str, model_save_path :str, batch_size: int = 16, 
                 epochs: int = 50, learning_rate: float = 0.001, img_size: tuple[int, int] =  (224, 224), 
                 validation_split: float = 0.1, optimizer: Optimizer = None,
                 metrics: list[str|Metric] = None, channels: int = 3,
                 do_rgb: bool = True, do_black_and_white: bool = False, do_mask: bool = False, do_depth: bool = False):
        """Initializes the Trainer class with the given parameters.

        Args:
            dataset_dir (str): Path to the dataset to train on.
            model_save_path (str): Path to save the trained model to.
            batch_size (int): Training batch size passed to fit(). Defaults to 16.
            epochs (int): Training epocs (repetitions over the dataset) passed to fit(). Defaults to 50.
            learning_rate (float): Learning_rate. Defaults to 0.001.
            img_size (tuple): Size of images input into the network. Defaults to (224, 224).
            validation_split (float): Validation split passed to fit(), must be between 0 and 1. Defaults to 0.1. Lower numbers are recommended, since we don't have much data to train on.
            optimizer (keras.optimizers.Optimizer): Optimizer to use for training. Keras model defaults to adam
            metrics (list[str|Metric]): List of metrics to use for training. Defaults to ["accuracy", "binary_accuracy"].
            channels (int): Number of channels in the input images. For example, 3 for RGB images, 4 for RGBD images. Defaults to 3 (RGB).
        """
        #Deal with mutable parameters:
        if metrics is None: metrics = ["accuracy", "binary_accuracy"]
        
        # Initialize known variables
        self.dataset_dir = dataset_dir
        self.model_save_path = model_save_path
        self.batch_size = batch_size
        self.epochs = epochs
        self.validation_split = validation_split
        self.img_size = img_size
        self.optimizer = optimizer
        self.metrics = metrics
        self.channels = channels

        #Stored preprocessing arguments
        self.do_rgb = do_rgb
        self.do_black_and_white = do_black_and_white
        self.do_mask = do_mask
        self.do_depth = do_depth

        # Ensure model save directory exists
        check_directory(os.path.dirname(model_save_path))

        # Initialize unknown variables
        self.train_data = None
        self.val_data = None
        print(dataset_dir)
        self.class_list = getClassesFromPath(os.path.join(dataset_dir))
        self.model = None
        self.history = None

        
    def load_tensor_data(self):
        self.x, self.y = getAllTensorDataFromPath(self.dataset_dir, cast_to_floats=True)
        self.input_shape = getInputShape(self.x)
        print(f'x.shape: {self.x.shape}, y.shape: {self.y.shape}')
        
        print('Training Input Shape: ', self.input_shape)
        #Shuffle the data
        shuffled_indeces = tf.random.shuffle(tf.range(self.x.shape[0]))
        self.x, self.y = tf.gather(self.x, shuffled_indeces), tf.gather(self.y, shuffled_indeces) #Apply the shuffling
        

    def initialize_model(self):
        """Initializes Ramiro's CNN model with Bundesliga’s classification task in mind."""
        normalize = {'type': "Activation", 'name': 'normalize', 'args': ['softmax']} #Apply softmax to inputs first

        conv1 = {'type': layers.Conv2D, 'name': 'conv1', 'args': [64, (3, 3)], 'kwargs': {'padding': 'same', 'groups': self.input_shape[-1]}}

        pool1 = {'type': layers.MaxPooling2D, 'name': 'pool1', 'args': [(2, 2)], 'kwargs': {'padding': 'same'}}

        conv2 = {'type': layers.Conv2D, 'name': 'conv2', 'args': [32, (3, 3)], 'kwargs': {'padding': 'same', 'groups': self.input_shape[-1]}}

        pool2 = {'type': layers.MaxPooling2D, 'name': 'pool2', 'args': [(2, 2)], 'kwargs': {'padding': 'same'}}

        conv3 = {'type': layers.Conv2D, 'name': 'conv3', 'args': [16, (5, 5)], 'kwargs': {'padding': 'same', 'groups': self.input_shape[-1]}}

        flatten = {'type': layers.Flatten, 'name': 'flatten', 'kwargs': {'data_format': "channels_last"}}

        dense1 = {'type': layers.Dense, 'name': 'dense1', 'size': 128, 'activation': 'relu'}

        dense2 = {'type': layers.Dense, 'name': 'dense2', 'size': 64, 'activation': 'relu'}

        dense3 = {'type': layers.Dense, 'name': 'dense3', 'size': len(self.class_list), 'activation': 'softmax'}

        layer_map = [normalize, conv1, pool1, conv2, pool2, conv3, flatten, dense1, dense2, dense3]

        ###Model Initialization
        self.model = Model(input_shape=self.input_shape, 
                           layer_map=layer_map, 
                           build=True,
                           class_list=self.class_list,
                           metrics=["accuracy", BinaryAccuracy(threshold=0.3)],
                           loss="categorical_crossentropy",
                           optimizer=self.optimizer, 
                           do_rgb=True,
                           do_depth=True,
                           do_mask=False,
                           do_black_and_white=False)
        self.model.summary()

    def get_callbacks(self):
        """Defines callbacks for training."""
        return [
            ModelCheckpoint(self.model_save_path, monitor="val_accuracy", save_best_only=True, verbose=1),
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1, start_from_epoch=4),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
        ]
    

    def train(self):
        """Trains the model with the loaded data and callbacks."""
        self.history, self.validation_data = self.model.fit(
            self.x,
            self.y,
            batch_size=self.batch_size,
            validation_split=self.validation_split,
            epochs=self.epochs,
            callbacks=self.get_callbacks(),
            verbose=1,
            return_val_data=True
        )
    
    def save_model(self) -> None:
        """Saves the trained model."""
        self.model.save(self.model_save_path)

    def run(self) -> None:
        """Runs the entire pipeline: data loading, model initialization, training, and saving."""
        ### GPU availability
        print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
        print("List of physical GPUs connected: ", tf.config.list_physical_devices('GPU'))

        ### Are CUDA and cuDNN available to tf?
        print(tf.sysconfig.get_build_info())
        
        
        self.load_tensor_data()
        self.initialize_model()
        self.train()
        self.save_model()

        save_validation_data(self.validation_data)

        del self.x, self.y
        clear_session()
        
        

def main():
    learning_rate = 0.001
    
    optimizer = Adam(learning_rate=learning_rate)
    
    trainer = Trainer(PROCESSED_PATH, MODEL_SAVE_PATH, 
                      metrics=["accuracy", BinaryAccuracy(threshold=0.2, name="bAccuracy 0.2")],
                      optimizer=optimizer)
    trainer.run()
    
    return trainer

if __name__ == "__main__":
    main()
