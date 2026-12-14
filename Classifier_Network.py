import os

from matplotlib import transforms
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
#!pip install seaborn
import seaborn as sn
import torch
#!pip install torchvision
from torchvision import transforms
from PIL import Image
#%pip install scikit-learn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
#%pip install "numpy<2"
from tqdm import tqdm

# The Multi-Layer Perceptron: 2 Hidden Layers of 256 neurons per layer
class MLP_2_256(nn.Module):

  def __init__(self, input_size, num_classes):
    super(MLP_2_256, self).__init__() # Initialise the nn.Module 
    self.classifier = nn.Sequential( # This is the operational part of the network, passing the image through the hidden layers
        *linear_relu(input_size, 256), 
        *linear_relu(256, 256),
        *linear_relu(256, 256),
        nn.Linear(256, num_classes),
    )

  def forward(self, x): # Callable method to pass an image "x" into
    x = x.view(x.size()[0], -1)  
    return self.classifier(x)



def linear_relu(dim_in, dim_out): # Relu : Nonlinear activation function to allow network to learn higher order behaviour
  return [nn.Linear(dim_in, dim_out), nn.ReLU(inplace=True)]

class GalaxyCNN(nn.Module): # Convolutional Neural Network 

    def __init__(self, num_classes=8): # Only need to specify the output classes
        super(GalaxyCNN, self).__init__()

        # Convolutional layers
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), # Apply a 3x3 learnable kernel
            nn.BatchNorm2d(32), # Normalises the Channels
            nn.ReLU(),
            nn.MaxPool2d(2) # Only keeps the largest value on a 2x2 kernel
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Reduce spatial dimensions
        self.pool = nn.AdaptiveAvgPool2d((1, 1)) # A learnable pool similar to MaxPool

        # Classification layers
        self.classifier = nn.Sequential( # The MLP section of the CNN, just 2 hidden layers, 256 and 128 neurons
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(), 
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x): # Same as MLP but calling Conv layers first

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x






class galaxies_Conv(Dataset): # Data set for CNN network

    def __init__(self, dataframe, image_path, transform=None):
        self.dataframe = dataframe.reset_index(drop=True) # Just loading the datafram in
        self.image_path = image_path

        if transform is None: # Applies any transformations to the image (just ToTensor())
            self.transform = transforms.ToTensor()
        else:
            self.transform = transform

    def __len__(self): # Method for returning number of images
        return len(self.dataframe)

    def __getitem__(self, idx): # Method for indexing
        row = self.dataframe.iloc[idx] # Find the specified image
        filename = row["filename"] # Finds the filename for that index

        image_location = os.path.join( # Creates a path to that image
            self.image_path,
            filename[:6], # First 6 didgits as that is the way GZ2 saves the folder paths
            filename
        )

        image = Image.open(image_location).convert("RGB") # Opens images in RGB

        image = self.transform(image) # Appies any given transformations

        label = int(row["label"]) # Finds corresponding label

        return image, torch.tensor(label, dtype=torch.long) # Returns the image, label combanation



class galaxies_MLP(Dataset): # Same idea as the CNN data loader, but with some subtle differences

    def __init__(self, dataframe, image_path, transform=None):

        self.dataframe = dataframe.reset_index(drop=True)
        self.image_path = image_path
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):

        row = self.dataframe.iloc[idx]

        # Get image filename
        filename = row["filename"]

        # Construct image location
        image_location = os.path.join(
            self.image_path,
            filename[:6],
            filename
        )

        # Load image
        image = Image.open(image_location).convert("L") # Converts the image to greyscale not RGB

        # Convert to tensor
        image = np.array(image, dtype=np.float32) / 255.0 # Normalises the values between 0 and 1 as 255 is max for RGB
        image = torch.tensor(image, dtype=torch.float32).flatten() # Flattens the image to a 1D array

        # Get label
        label = int(row["label"])

        return image, torch.tensor(label, dtype=torch.long)


def train(model, loader, f_loss, optimizer, device): # The trainer function
  model.train() # Puts the model in "training mode"
  for inputs, targets in tqdm(loader): # Loops through the images and labels in the loader, tqdm for progress bar
    inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True) # Sends the inputs and labels to the device (GPU)
    optimizer.zero_grad() # Zeros the gradient from any previous learning as that would interfere with current learning
    outputs = model(inputs) # The models guesses
    loss = f_loss(outputs, targets) # The loss from those guesses, how confident is the model?
    loss.backward() # Performs the backpropagation to adjust weights and biases to learn
    optimizer.step() # Updates the optimiser to account for new learning


def test(model, loader, f_loss, device): # Comparable to the trainer
  model.eval() # Puts the model in "Evaluation Mode", no weights and biases get updated 
  N, tot_loss, correct = 0, 0.0, 0.0 # Metrics to track for the model 
  with torch.no_grad(): # Disables gradient calculations which would be wasted processing power
    for inputs, targets in tqdm(loader): 
      inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
      outputs = model(inputs)
      N += inputs.shape[0] # Increases the total images processed
      tot_loss += f_loss(outputs, targets) # Increases the total loss
      predicted_targets = outputs.argmax(dim=1) # Finds the models predicion 
      correct += (predicted_targets == targets).sum().item() # If prediction is correct then it adds one to the correct counter
  return tot_loss / N, correct / N # Returns normalised loss and accuracy 
