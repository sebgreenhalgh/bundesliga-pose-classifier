# Historical training-loop adaptations from Keras (Apache-2.0). See THIRD_PARTY_NOTICES.md.
#Model architecture
from __future__ import annotations

import warnings
import numpy as np
import contextlib
import os

import tensorflow as tf
import tensorflow.python.eager.context as tf_context

from keras import Model as kerasModel
from keras import layers, Layer, Metric
from keras.src import tree
from keras.src import callbacks as callbacks_module
from keras.src import optimizers as optimizers_module

from keras.src.optimizers import Adam, Optimizer

from keras.src.trainers.data_adapters import data_adapter_utils
from keras.src.trainers.data_adapters import array_slicing
from keras.src.trainers.epoch_iterator import EpochIterator

from keras.src.utils import traceback_utils

from src.data_loader import processImage
from src.utils import readyTensor

import cv2


#MAIN TODO's:
#Nothing really!

class Model(kerasModel):
    """
    This class is the custom model object, which inherits from keras.Model.
    Strongly recommended to check example_model.py for a simple example of how to use this class.
    """

    def __init__(self, layer_map: list[dict[str: ...]], input_shape: (tuple[int]) | int = None, build: bool = False, 
                 model_args: dict = None, learning_rate: float = 0.001, loss: str = "categorical_crossentropy",
                 metrics: list[str] = None, optimizer: Optimizer = None, adam_args: dict = None, class_list: list = None,
                 do_rgb: bool = True, do_black_and_white: bool = False, do_mask: bool = False, do_depth: bool = False):
        """
        Constructor. Strongly recommended to check example_model.py for a good example of how to implement this class.
        
        Parameters:
            layer_map: List of dicts with instructions on the parameters and the order of the layers of the model.
                Has the format of [layer1, layer2, ...], where each element is a dictionary with the following format:
                {
                    'type': keras.Layer,        #keras.Layer or its subclass from the keras.layers module
                    'name': str,                #name of the layer (optional)
                    'activation': str,          #activation function of the layer (see keras documentation)
                    'size': int,                #size of the layer, only works predictably for Dense layers.
                    'args': list[any]           #optional positional arguments for the layer constructor, unpacked before the kwargs
                    'kwargs': dict[str: any],   #optional keyword arguments to pass into the layer constructor

                }
        
            build (bool): Dictates whether the model is built immediately or not. If true, must provide an input_shape as well.
        
            input_shape (tuple[int] | int): Dimensions of the tensor input into the network in the format of (dim1, dim2, ...). Passing an int x instead of a tuple is equivalent to (x,). Do not pass the batch_size as a dimension in the tuple, ignore it. This argument only applies if build is set to True.
        
            model_args (dict[str:any]): Optional kwargs to pass into the keras.Model constructor.
        
            learning_rate (float): Learning rate argument passed into the ADAM optimizer.
        
            loss (str): Loss function string representation passed into self.compile
        
            metrics (list[str | keras.Metric]): Metrics passed into self.compile
        
            adam_args (dict[str:any]): Optional kwargs to pass into the ADAM optimizer constructor.
        
            class_list (list[str]): Optional list of class names for the model to use when classifying. If not provided, a few useful methods will not work.
            
            
        Returns:
            None
        """

        #Set default variables
        if model_args is None: model_args = {}  
        
        if metrics is None: metrics = ['accuracy']
        
        if adam_args is None: adam_args = {}

        #Initialize default optimizer
        if optimizer is None: optimizer = Adam(learning_rate=learning_rate, **adam_args)

        #Initialize tf model
        try:
            super().__init__(**model_args)
        except Exception as e:
            raise ValueError("Incorrect arguments passed to the model constructor.\n{e}")
        
        #Add layers to network
        self.layer_list: list = [] #TODO Reconsider using this
        self.buildModelArchitecture(layer_map)
        
        #Stored data 
        self.input_shape = input_shape
        self.layer_map = layer_map
        self.learning_rate = learning_rate
        self.class_list = class_list
        
        #Stored preprocessing arguments
        self.do_rgb = do_rgb
        self.do_black_and_white = do_black_and_white
        self.do_mask = do_mask
        self.do_depth = do_depth
        
        #Compile
        self.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        
        #Build (a test pass through the network to initialize parameters)
        if build and input_shape is not None: self.build(input_shape)
    
    #Quesiton: why do we need layer_map argument?
    def buildModelArchitecture(self, layer_map: list[dict]) -> None:
        """
        This function builds the model's architecture.

        Parameters:
            layer_map (list[dict]): See constructor parameter layer_map
        """
        #Loop through layers in layer_map
        for layer_index in range(len(layer_map)):

            #Get layer_dict
            layer_dict = layer_map[layer_index].copy()
            
            #Handling positional args of the layer constructor
            if layer_dict.get('args', None) is None: layer_dict['args'] = []
            args: list = layer_dict.get('args', [])
            
            #Handling kwargs of the layer constructor
            if layer_dict.get('kawrgs', None) is None: layer_dict['kwargs'] = {}
            kwargs: dict = layer_dict.get('kwargs', {})
            
            #If given, add activation to the kwargs.
            layer_activation = layer_dict.get('activation', None)
            if layer_activation is not None: kwargs['activation'] = layer_activation
            
            #If given, add size to the kwargs.
            layer_size = layer_dict.get('size', None)
            if layer_size is not None: kwargs['units'] = layer_size
            
            #If given, get raw_layer_type, if not, cry about it.
            raw_layer_type = layer_dict.get('type', None)
            if raw_layer_type is None: raise Exception(f'No layertype given to layer {layer_index} during construction')
            
            #Parse the layer_type
            layer_type = Model.parseLayerType(raw_layer_type)
            
            #Initialize layer
            if len(args) == 0: layer = layer_type(**kwargs)
            else: layer = layer_type(*args, **kwargs)
            
            #Add some possibly useful information to the layer.
            try:
                layer.name = layer_dict.get('name', layer.name) #layer.name is pre-built into keras.Model, hence the optional custom name
            except:
                pass
            
            layer.size = layer_dict.get('size', None) #layer.size could end up being None (possible problem?).
            
            #Append to layer_list. 
            self.layer_list.append(layer) #For some reason, tf wants me to save the layer somewhere that is not its default self.layers list.
        
    #TODO: think if we want to implement shortcuts for the strings
    @staticmethod
    def parseLayerType(layer_type: str | Layer) -> Layer:
        """
        Parses a layer given a string with its name. Supports all layers that exist in keras.layers.
        Used in buildModelArchitecture as a shortcut.

        Parameters:
            layer_type:
            Either a keras layer or a string with its name.

        Returns:
            A keras.layers.Layer subclass based on the argument given.
        """
        if type(layer_type) is str:
            try:
                layer_class = getattr(tf.keras.layers, layer_type)
                return layer_class
            except AttributeError:
                raise ValueError(f"Layer '{layer_type}' does not exist in tf.keras.layers.")
        
        #For now, return raw input
        return layer_type
    
    
    #TODO: Try to make it safer? It's already pretty fast
    def call(self, input: tf.Tensor) -> tf.Tensor:
        """
        Call method.

        Parameters:
            input (tf.Tensor): A tensor with input data to be processed.

        Returns:
            An output tensor with predictions.
        """
        #Check dimensions
        
        
        #Initialize tensor
        outputTensor: tf.Tensor = input
        
        #Pseudo-recursion through the layers
        for layer in self.layer_list: 
            outputTensor = layer(outputTensor)
        
        #Return final layer
        return outputTensor
    
    def build(self, input_shape: tuple[int] | int):
        """
        A simple build method.
        Also works as a check to see if anything crashes in a forwardpass.

        Parameters:
            input_shape tuple[int] | int: Dimensions of input to build the model on.
        """
        #Determine/check shape
        if type(input_shape) == int: input_shape = (1, input_shape,)
        elif type(input_shape) == tuple: input_shape = (1, *input_shape,)
        else: 
            raise Exception(f"Invalid input_shape: {input_shape} of type {type(input_shape)} has been passed to self.build(), expected int or tuple[int]")
        
        dummy_input = tf.ones(shape=input_shape)
        
        #Run it through the model
        for layer in self.layer_list: 
            dummy_input = layer(dummy_input) 
        super().build(input_shape)
    
    def mapToClass(self, x: tf.Tensor) -> str:
        """
        WARNING: 
        Method only works if the model was provided with a class_list during initialization.

        Parameters:
            x (tf.Tensor): An output tensor with predictions.

        Returns:
            The class with the highest probability in x.
        """
        #Get the integer index of the highest value in the output tensor
        return self.class_list[tf.argmax(x, axis=1).numpy()[0]]
    
    def train_step(self, data):
        """
        Training method.

        Parameters:
            data:

        Returns:
            Metrics.
        """

        #Unpacking data using a utility function from keras
        x, y, sample_weight = data_adapter_utils.unpack_x_y_sample_weight(data)

        #Forward pass
        with tf.GradientTape() as tape:
            #Get y_pred
            if self._call_has_training_arg:
                y_pred = self(x, training=True)
            else:
                y_pred = self(x)
                
            #Compute loss
            loss = self.compute_loss(
                x=x, y=y, y_pred=y_pred, sample_weight=sample_weight
            )
            
            #Log loss
            self._loss_tracker.update_state(
                loss, sample_weight=tf.shape(tree.flatten(x)[0])[0]
            )

            #Scale loss using optimizer
            if self.optimizer is not None:
                loss = self.optimizer.scale_loss(loss)

            if self.trainable_weights:
                #Compute gradients
                trainable_weights = self.trainable_weights
                gradients = tape.gradient(loss, trainable_weights)

                #Update weights
                self.optimizer.apply_gradients(zip(gradients, trainable_weights))
            else:
                warnings.warn("The model does not have any trainable weights.")

            #We return some metrics, apparently
            return self.compute_metrics(x, y, y_pred, sample_weight=sample_weight)
    
    @traceback_utils.filter_traceback
    def fit(
        self,
        x=None,
        y=None,
        batch_size=None,
        epochs=1,
        verbose="auto",
        callbacks=None,
        validation_split=0.0,
        validation_data=None,
        shuffle=True,
        class_weight=None,
        sample_weight=None,
        initial_epoch=0,
        steps_per_epoch=None,
        validation_steps=None,
        validation_batch_size=None,
        validation_freq=1,
        smart_stop=False,
        return_val_data=False
    ):
        """
        This is the normal .fit method from keras, weirdified for our use-case.
        
        Parameters:
            x (tf.Tensor | np.ndarray): Input data. x_train. Exactly what you are thinking.

            y: (tf.Tensor | np.ndarray): Output data. y_train. Exactly what you are thinking.

            epochs (int): Number of epochs to train the model. An epoch is an iteration over the entire x and y data provided. Testing shows somewhere between 6-8 is good.
            
            batch_size (int): Batch size for training. If none is given, 32 is the default (which is the best anyways, per my testing).
            
            smart_stop (bool): If True, the model will stop training if the loss becomes nan. Default is False. This method is a really shitty scapegoat and I don't think it actually works.
            
            validation_split (float): Fraction of the training data to be used as validation data. 

            callbacks (list[keras.callbacks.Callback]):  List of callbacks to apply during training. See keras documentation for more info.

        Returns:
        History of training.        
        """

        self._assert_compile_called("fit")
        #TODO: respect compiled trainable state
        self._eval_epoch_iterator = None
        if validation_split and validation_data is None:
            #Create the validation data using the training data. Only supported for TF/numpy/jax arrays.
            (x, y, sample_weight,), validation_data = array_slicing.train_validation_split((x, y, sample_weight), validation_split=validation_split)

        if validation_data is not None:
            (val_x, val_y, val_sample_weight,) = data_adapter_utils.unpack_x_y_sample_weight(validation_data)

        #Create an iterator that yields batches for one epoch.
        epoch_iterator = TFEpochIterator(
            x=x,
            y=y,
            sample_weight=sample_weight,
            batch_size=batch_size,
            steps_per_epoch=steps_per_epoch,
            shuffle=shuffle,
            class_weight=class_weight,
            distribute_strategy=self.distribute_strategy,
            steps_per_execution=self.steps_per_execution,
        )

        #Container that configures and calls callbacks.
        if not isinstance(callbacks, callbacks_module.CallbackList):
            callbacks = callbacks_module.CallbackList(
                callbacks,
                add_history=True,
                add_progbar=verbose != 0,
                verbose=verbose,
                epochs=epochs,
                steps=epoch_iterator.num_batches,
                model=self,
            )

        self.stop_training = False
        self.make_train_function()
        callbacks.on_train_begin()
        training_logs = None
        logs = None
        initial_epoch = self._initial_epoch or initial_epoch
        for epoch in range(initial_epoch, epochs):
            self.reset_metrics()
            callbacks.on_epoch_begin(epoch)
            with epoch_iterator.catch_stop_iteration():
                for step, iterator in epoch_iterator.enumerate_epoch():
                    callbacks.on_train_batch_begin(step)
                    logs = self.train_function(iterator)
                    #logs = self._pythonify_logs(logs)
                    callbacks.on_train_batch_end(step, logs)
                    logged_loss = logs.get('loss', None).numpy()
                    
                    if np.isnan(logged_loss) and smart_stop:  ###Stop if loss is nan
                        self.stop_training = True
                        print("Loss is nan, stopping training.")
                    
                    if self.stop_training:
                        break

            #Override with model metrics instead of last step logs if needed.
            epoch_logs = dict(self._get_metrics_result_or_logs(logs))

            #Run validation.
            if validation_data is not None and self._should_eval(epoch, validation_freq):
                #Create EpochIterator for evaluation and cache it.
                if getattr(self, "_eval_epoch_iterator", None) is None:
                    self._eval_epoch_iterator = TFEpochIterator(
                        x=val_x,
                        y=val_y,
                        sample_weight=val_sample_weight,
                        batch_size=validation_batch_size or batch_size,
                        distribute_strategy=self.distribute_strategy,
                        steps_per_execution=self.steps_per_execution,
                        steps_per_epoch=validation_steps,
                        shuffle=False,)
                val_logs = self.evaluate(
                    x=val_x,
                    y=val_y,
                    sample_weight=val_sample_weight,
                    batch_size=validation_batch_size or batch_size,
                    steps=validation_steps,
                    callbacks=callbacks,
                    return_dict=True,
                    _use_cached_eval_dataset=True,)
                val_logs = {"val_" + name: val for name, val in val_logs.items()}
                
                epoch_logs.update(val_logs)

            callbacks.on_epoch_end(epoch, epoch_logs)
            training_logs = epoch_logs
            if self.stop_training:
                break

        if (
            isinstance(self.optimizer, optimizers_module.Optimizer)
            and epochs > 0
        ):
            self.optimizer.finalize_variable_values(self.trainable_weights)

        #If _eval_epoch_iterator exists, delete it after all epochs are done.
        if getattr(self, "_eval_epoch_iterator", None) is not None:
            del self._eval_epoch_iterator
        callbacks.on_train_end(logs=training_logs)
        if return_val_data:
            return self.history, validation_data
        return self.history
    
    
    #Prediction methods
    
    def predictSimple(self, input: list) -> tf.Tensor:
        """
        Meant for debugging. 
        
        Parameters:
            input 1D vanilla list.
            
        Returns:
        A 2D tensor (1, len(input)) input in the model
        """
        return self(tf.constant((1, *input)))

    def classify(self, input: tf.Tensor|np.ndarray|str, num_choices: int = 1, return_confidence: bool = False, return_dict: bool = False, do_preprocessing: bool = True) -> str:
        """
        WARNINGS: 
        Method only works if the model was provided with a class_list during initialization.
        Make sure to input valid RGB images. This function uses cv2.imread to read paths.
        
        Parameters:
            input (tensor | ndarray | str): If a string is passed, it is assumed to be a path and the image is collected from there. ndarrays and tensors must have shape (1, ...) AKA a batch size of 1.  If the first dimension is not 1, the method will attempt to expand the dimensions of the input tensor, adding a first dimension of 1.  This is weird, but useful for testing, just keep in mind when debugging.

            num_choices (int): Number of choices to return

            return_confidence (bool): If True, the method will return a string with the class name and the confidence of the model in that class.  If False, only the class name will be returned.

        Returns: 
            str: The class name of the highest confidence classes in the model's output tensor, based on num_choices. If return_confidence is True, the string will also contain the confidence of the model in that class.
        """
        
        if self.class_list is None: raise Exception("No class_list provided during model initialization, cannot classify.")
        output = None #Just in case
        
        #Handling path inputs
        if type(input) == str:
            img_path = input
            
            if not os.path.exists(img_path): raise Exception(f"Could not find an image in path given: {img_path}")
            
            input = cv2.imread(img_path)
           
            
            if input is None: raise Exception(f"Failed to read image at the given path: {img_path}")

        input = tf.convert_to_tensor(input, dtype=tf.float32)
        
        ###Running preprocessing through input
        if do_preprocessing:
            if tf.is_tensor(input): input = input.numpy()
                
            input = readyTensor(processImage(
                                input,
                                do_resize=True,
                                target_size=(self.input_shape[0], self.input_shape[1]),
                                do_rgb=self.do_rgb,
                                do_black_and_white=self.do_black_and_white,
                                do_mask=self.do_mask,
                                do_depth=self.do_depth,
                                do_depth_before_resize=True,
                                return_tensor=True
                                ))
        
        if type(input) == list: raise Exception("Lists not accepted as input in to classify(), please input a tensor or numpy ndarray")
        else: 
            if input.shape[0] != 1: input = tf.expand_dims(input, axis=0) #If input is a tensor or numpy array, make sure it has a batch size of 1
            print(input)
            try: output = self(input) #If input is a tensor or numpy array, just run it through the model
            except Exception as e: raise Exception(f"Error while doing self(input), make sure the tensor is of shape (1, ...). Exception: {e}") from e
        
        

        if num_choices == 1: 
            index = tf.argmax(output, axis=1).numpy()[0] #Get the integer index of the highest value in the output tensor
            
            if not return_dict:
                if not return_confidence: return self.class_list[index] #If not returning confidence, return the class name
                else: return f"Class: {self.class_list[index]}, Confidence: {output.numpy()[0][index]}"
            else:
                return {'class': self.class_list[index], 'confidence':output.numpy()[0][index]}
        
        else:
            indexes = tf.math.top_k(output, k=num_choices).indices.numpy()[0] #Get the integer indexes of the highest values in the output tensor
            
            if not return_dict:
                if not return_confidence: return [self.class_list[i] for i in indexes]
                else: 
                    outputstr = ""
                    for i in indexes: outputstr += f"Class: {self.class_list[i]}, Confidence: {output.numpy()[0][i]}\n"
                    
                    return outputstr
            else:
                output = []
                for i in indexes: output.append({'class': self.class_list[i], 'confidence': output.numpy()[0][indexes]})
                
                return outputstr

    
    #Dunder methods
    def __repr__(self) -> str:
        return super().__repr__() + " I am a fancy subclass"


class TFEpochIterator(EpochIterator):
    """
    An internal helper class, derived from EpochIterator from keras and having the same idea.
    Iterates through training epochs and keeps track of training progress.
    """

    def __init__(self, distribute_strategy=None, *args, **kwargs):
        """
        Constructor.

        Parameters:
            distribute_strategy: tf.distribute.Strategy
            Specification of a strategy that should be used when building an executing the model.

            args: dict
            Args to be passed to the super constructor.

            kwargs: dict
            Kwargs to be passed to the super constructor.
        """
        super().__init__(*args, **kwargs)
        self._distribute_strategy = distribute_strategy
        dataset = self._get_iterator()
        if not isinstance(dataset, tf.distribute.DistributedDataset):
            dataset = self._distribute_strategy.experimental_distribute_dataset(
                dataset
            )
        self._distributed_dataset = dataset
        self._steps_seen = 0

    def _get_iterator(self):
        """
        Returns:
        A TensorFlow dataset from a data adapter during training.
        """
        return self.data_adapter.get_tf_dataset()

    def enumerate_epoch(self):
        """
        Iterates over batches within an epoch during training.
        """
        if self.steps_per_epoch:
            if not self._current_iterator:
                self._current_iterator = iter(self._distributed_dataset)
            for step in range(
                0, self.steps_per_epoch, self.steps_per_execution
            ):
                yield step, self._current_iterator
        else:
            iterator = iter(self._distributed_dataset)
            if self.num_batches:
                for step in range(
                    0, self.num_batches, self.steps_per_execution
                ):
                    yield step, iterator
            else:
                step = -1
                while True:
                    step += self.steps_per_execution
                    self._steps_seen = step + 1
                    yield step, iterator
        self.data_adapter.on_epoch_end()

    def tf_sync(self):
        """
        Synchronization of training state during an epoch.
        """
        tf_context.async_wait()

    @contextlib.contextmanager
    def catch_stop_iteration(self):
        """
        Catches errors when an iterator runs out of data.
        """
        try:
            yield
            self.tf_sync()
        except (StopIteration, tf.errors.OutOfRangeError):
            if self._num_batches is None:
                self._num_batches = self._steps_seen
            warnings.warn(
                "Your input ran out of data; interrupting training. "
                "Make sure that your dataset or generator can generate "
                "at least `steps_per_epoch * epochs` batches. "
                "You may need to use the `.repeat()` "
                "function when building your dataset.",
                stacklevel=2,
            )
            self._current_iterator = None
            self.data_adapter.on_epoch_end()


#END OF CLASS
######################################################################################################################################


#Outside the class. Example implementation
def main():
    #Very simple model structure to show how to make layers
    layer1 = {
        'type': "Dense",
        'name': '1',
        'size': 10,
        'activation': 'relu'
    }
    #These ways of defining the function are all equivalent.
    layer2 = {
        'type': layers.Dense,
        'name': '2',
        'args': [10],
        'kwargs': {'activation': 'relu'}
    }
    
    model = Model([layer1, layer2], input_shape=3, build=True) #Model definition (layerMap, kwargs...)
    model.summary()

if __name__ == '__main__':
    main()
