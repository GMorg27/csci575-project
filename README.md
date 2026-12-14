# Convolutional Neural Network for Facial Expression Recognition
Geoff Morgan - 10914082

CSCI 575


## Architecture
Programming language - **Python**

### Layers
There are 6 unique layers to the CNN, implemented in the `layers` directory. They are: input layer, convolutional layer, activation layer, pooling layer, flattening layer, and fully connected layer. The default hyperparameter configurations for each layer can be adjusted in `layers/config.json`.

Each layer (apart from the input layer) implements both `forward()` and `backward()` methods for the forward pass and backpropogation, respectively.

#### Input Layer - `layers/input_layer.py`
- Input: image *path*
- Output: matrix representation of the image, scaled and padded to `(width, height)` and normalized

#### Convolutional Layer - `layers/convolutional_layer.py`
- Input: a batch of images from the input layer
- Output: a batch of `num_filters` feature maps corresponding to kernels of size `kernel_size` sliding across the image

#### Activation Layer - `layers/activation_layer.py`
- Input: a batch of arbitrarily-sized multidimensional arrays
- Output: a batch of multidimensional arrays of the same size after applying an activation function to each element
- Supported functions: ReLU, Leaky ReLU, Hyperbolic Tangent, Softmax

#### Pooling Layer - `layers/pooling_layer.py`
- Input: a batch of feature maps from the convolutional layer after being passed through the activation layer
- Output: a batch of downsampled feature maps after sliding kernels of size `kernel_size` across each input
- Supported poolings: max pooling, average pooling

#### Flattening Layer - `layers/flattening_layer.py`
- Input: a batch of multidimensional arrays
- Output: a flattened multidimensional array preserving only the batch dimension

#### Fully Connected Layer - `layers/fully_connected_layer.py`
- Input: a batch of flattened vectors
- Output: a batch of `num_neurons` outputs corresponding to weighted sums of the input vectors computed at each neuron
- During training, `forward()` disables random neurons with probability `dropout`. During prediction, no neurons are dropped.


### Losses
Only one loss function, categorical cross-entropy, is implemented, within `losses/caegorical_cross_entropy.py`. `forward()` returns the average loss over a batch of true and predicted labels. `backward()` computes the average gradient.


### Tests
- `tests/dataset_test.py` - Test that image paths from the dataset directory can be loaded and split into train, validation, and test sets.
- `tests/layers_test.py` - Pass a single image through the layers and visualize the output at each layer.


### Training
Specify training parameters in `training/config.json`. This includes the labels to look for, the train/validation/test split, the learning rate, the number of epochs, and the batch size.

By default, images from the dataset ending in "_2" or "_4" are not included, as they are lower-resolution versions of existing images.

#### Files
- `training/train.py` - The training suite entry point. Builds and trains a model and produces the following evaluation metrics: accuracy, precision, recall, f1-score, confusion matrix. Each metric is averaged over multiple folds.
- `training/dataset.py` - Recursively reads all file paths in the dataset directory and splits them into train/validation/test sets, grouped by the subjects' names. Passes the paths through the input layer.
- `training/model.py` - Encapsulates a list of layers and performs training steps.
- `training/sgd_optimizer.py` - Stochastic gradient descent (SGD) optimizer used by the `Model` class to train

#### Default Model
The current configuration of the model in `training/train.py` is shown below:
![Diagram of default model layers](layer-diagram.png)


## How to Use
Install required dependencies:
```
pip install -r requirements.txt
```

Test that the dataset directory can be loaded and split into train/validation/test:
```
python -m tests.dataset_test ./dataset/
```

Visualize the output at each layer for a single image:
```
python -m tests.layers_test ./dataset/<person>/<filename>.pgm
```

Train the model with evaluation metrics:
```
python -m training.train ./dataset/
```
- Adjust training parameters in `training/config.json`. You may want to try out changing `learning_rate`, `epochs`, and `batch_size`.
- To remove face images with sunglasses from training, add "sunglasses" to the "no_train_keywords" list in `training/config.json`.
- The model to be trained is built within `build_model()` in `training/train.py` (line 29). If you want to adjust the model itself, you can customize the list of layers here. Each layer's hyperparameters can be specified in its constructor, or hyperparameter defaults can be set in `layers/config.json`.
