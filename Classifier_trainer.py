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
from Classifier_Network import galaxies, MLP_2_256, train, test
#from tqdm import tqdm


def main():
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  print(f'Using device: {device}')

  test_csv_path = "/home/sean-feely/Desktop/GZ2/gz2_test_catalog.parquet"
  train_csv_path = "/home/sean-feely/Desktop/GZ2/gz2_train_catalog.parquet"

  train_df = pd.read_parquet(train_csv_path)
  test_df = pd.read_parquet(test_csv_path)


  train_df["label"] = train_df["label"].replace(-1, 7)
  test_df["label"] = test_df["label"].replace(-1, 7)

  print("Data Frame Loaded")

  image_path = "/home/sean-feely/Desktop/GZ2/images"

  # Split training data into train (80%) and validation (20%)
  train_df, valid_df = train_test_split(
      train_df,
      test_size=0.20,
      random_state=42,
      stratify=train_df["label"]
  )

  train_dataset = galaxies(train_df, image_path)
  valid_dataset = galaxies(valid_df, image_path)
  test_dataset = galaxies(test_df, image_path)

  
  # GPU optimisation
  torch.backends.cudnn.benchmark = True

  BATCH_SIZE = 64
  trainloader = DataLoader(
      train_dataset,
      batch_size=BATCH_SIZE,
      shuffle=True,
      num_workers=4,
      pin_memory=True,
      persistent_workers=True,
      prefetch_factor=2
  )

  validloader = DataLoader(
      valid_dataset,
      batch_size=BATCH_SIZE,
      shuffle=False,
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

  model = MLP_2_256(424 * 424, 8).to(device)
  optimizer = torch.optim.Adam(model.parameters())
  f_loss = torch.nn.CrossEntropyLoss()

  print("Model Ready")
  ############


######### Training Loop Start ##################

  epochs = 10  # Reduced for quick sanity check
  train_loss_lst, train_acc_lst = [], []
  val_loss_lst, val_acc_lst = [], []

  for t in range(epochs):
    train(model, trainloader, f_loss, optimizer, device)
    train_loss, train_acc = test(model, trainloader, f_loss, device)
    val_loss, val_acc = test(model, validloader, f_loss, device)

    train_loss_lst.append(train_loss)
    train_acc_lst.append(train_acc)
    val_loss_lst.append(val_loss)
    val_acc_lst.append(val_acc)
    print(
        f'Epoch {t:2d} | Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | Val'
        f' Loss: {val_loss:.4f}, Acc: {val_acc:.4f}'
    )

  # 7. Final Test Evaluation & Confusion Matrix
  predicted_target, targets_lst = [], []
  model.eval()
  with torch.no_grad():
    for inputs, targets in testloader:
      inputs = inputs.to(device)
      outputs = model(inputs)
      predicted_target.append(outputs.argmax(dim=1).cpu())
      targets_lst.append(targets)

  predicted_target = torch.cat(predicted_target, dim=0).numpy()
  targets_lst = torch.cat(targets_lst, dim=0).numpy()

  print('\nClassification Report:')
  print(classification_report(targets_lst, predicted_target))

if __name__ == "__main__":
  main()