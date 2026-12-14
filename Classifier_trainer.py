import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
#!pip install seaborn
import seaborn as sn
import torch
#!pip install torchvision
import torchvision
from PIL import Image
#%pip install scikit-learn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
#%pip install "numpy<2"
from Classifier_Network import MLP_2_256, galaxies_MLP, train, test
#from tqdm import tqdm


def main():
  model_name = input("Enter model name: ") # User input for the model name

  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # Runs GPU if possible
  print(f'Using device: {device}')

  # Parquet file path, kind of like a compressed CSV
  test_csv_path = "/home/sean-feely/Desktop/GZ2/gz2_test_catalog.parquet"
  train_csv_path = "/home/sean-feely/Desktop/GZ2/gz2_train_catalog.parquet"

  # Loads the data frames
  train_df = pd.read_parquet(train_csv_path)
  test_df = pd.read_parquet(test_csv_path)

  # Relabelling the data from 8 classes to 2 classes
  # "Not Interesting" Glaxies | Not Spiral | Replacing all the unique labels with 0
  train_df["label"] = train_df["label"].replace(-1, 0)
  test_df["label"] = test_df["label"].replace(-1, 0)

  train_df["label"] = train_df["label"].replace(1, 0)
  test_df["label"] = test_df["label"].replace(1, 0)

  train_df["label"] = train_df["label"].replace(2, 0)
  test_df["label"] = test_df["label"].replace(2, 0)

  train_df["label"] = train_df["label"].replace(3, 0)
  test_df["label"] = test_df["label"].replace(3, 0)

  train_df["label"] = train_df["label"].replace(-1, 0)
  test_df["label"] = test_df["label"].replace(-1, 0)

  # Interesting Galaxies | Spiral Galaxies | Replacing all the uniqu labels with 1
  train_df["label"] = train_df["label"].replace(4, 1)
  test_df["label"] = test_df["label"].replace(4, 1)

  train_df["label"] = train_df["label"].replace(5, 1)
  test_df["label"] = test_df["label"].replace(5, 1)

  train_df["label"] = train_df["label"].replace(6, 1)
  test_df["label"] = test_df["label"].replace(6, 1)

  print("Data Frame Loaded")

  # Path to image directory
  image_path = "/home/sean-feely/Desktop/GZ2/images"

  # Split training data into train (80%) and validation (20%)
  train_df, valid_df = train_test_split(
      train_df,
      test_size=0.20,
      random_state=42,
      stratify=train_df["label"]
  )

  # Load up the train, validation and test datasets
  train_dataset = galaxies_MLP(train_df, image_path)
  valid_dataset = galaxies_MLP(valid_df, image_path)
  test_dataset = galaxies_MLP(test_df, image_path)

  
  # GPU optimisation | Allows pytorch to use better algorithms depending on the data
  torch.backends.cudnn.benchmark = True

  BATCH_SIZE = 32 # Number of batches to loop over

  # Creating the Dataloaders to pass into the neural network | Prepping the data in a way the nn likes
  trainloader = DataLoader( 
      train_dataset,
      batch_size=BATCH_SIZE,
      shuffle=True, # Shuffle image order so the nn doesn't learn the order
      num_workers=4, # Number of images to process at once
      pin_memory=True, # Keeps data on CPU until ready to be shifted over to GPU
      persistent_workers=True, # Keeps workers active on loops
      prefetch_factor=2 # How mant batches to preload ahead of the workers using them, saves time when working on GPU
  )

  validloader = DataLoader(
      valid_dataset,
      batch_size=BATCH_SIZE,
      shuffle=False, # No need to shuffle when not learning just wasting processing time
      num_workers=4,
      pin_memory=True,
      persistent_workers=True
  )

  testloader = DataLoader(
      test_dataset,
      batch_size=BATCH_SIZE,
      shuffle=False,
      num_workers=4,
      pin_memory=True,
      persistent_workers=True
  )

  print("Data Loaders Ready")

  model = MLP_2_256(input_size=424*424, num_classes=2).to(device) # Create the nn and send it to the GPU or CPU | MLP-> input size and number of classes : CNN -> Number of classes
  optimizer = torch.optim.Adam(model.parameters()) # Set the Adam optimiser (industry standard)
  class_weights = torch.tensor([0.781, 0.219]).to(device)  # Unbalanced data set, ~78% Not Spiral and ~22% Spiral
  f_loss = torch.nn.CrossEntropyLoss(weight=class_weights) # Sets the crossEntropyLoss function

  print("Model Ready")
  ############


######### Training Loop Start ##################

  epochs = 10  # Number of times to loop through the data set (10 as stopped improving significantly after that)
  train_loss_lst, train_acc_lst = [], [] # Empty arrays to save parameters after each training epoch
  val_loss_lst, val_acc_lst = [], []

  accuracy = 0 #Reference for previous best accuracy



  for t in range(epochs): # Loop over the Epochs, all the data 
    train(model, trainloader, f_loss, optimizer, device) # Trains the Network
    train_loss, train_acc = test(model, trainloader, f_loss, device) # The loss and accuracy from the training data
    val_loss, val_acc = test(model, validloader, f_loss, device) # The loss and accuracy for the validation data

    # Saving this data to the lists
    train_loss_lst.append(train_loss)
    train_acc_lst.append(train_acc)
    val_loss_lst.append(val_loss)
    val_acc_lst.append(val_acc)
    print( # Print the data out each epoch
        f'Epoch {t:2d} | Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | Val'
        f' Loss: {val_loss:.4f}, Acc: {val_acc:.4f}'
    )

    if val_acc > accuracy: # Save new model if accuracy is better than previous best
      accuracy = val_acc
      best_model = model
      
  # Save the best model to the path
  torch.save(best_model.state_dict(), f"/home/sean-feely/Desktop/Classifier_Network/Trained_Networks/{model_name}.pth")
  model = best_model

  # Final Test Evaluation & Confusion Matrix
  predicted_target, targets_lst = [], []
  model.eval()
  with torch.no_grad():
    for inputs, targets in testloader: # Looping over the test loader to see how good the model is on an independent data set.
      inputs = inputs.to(device)
      outputs = model(inputs)
      predicted_target.append(outputs.argmax(dim=1).cpu()) # Sends the outputted guesses to the cpu
      targets_lst.append(targets)

  predicted_target = torch.cat(predicted_target, dim=0).numpy() 
  targets_lst = torch.cat(targets_lst, dim=0).numpy()

  print('\nClassification Report:')
  print(classification_report(targets_lst, predicted_target)) # How good is the model at the end of training

if __name__ == "__main__":
  main()