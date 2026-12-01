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
from tqdm import tqdm


# 1. Device Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

class galaxies(Dataset):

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
        image = Image.open(image_location).convert("L")

        # Convert to tensor
        image = np.array(image, dtype=np.float32) / 255.0
        image = torch.tensor(image, dtype=torch.float32).flatten()

        # Get label
        label = int(row["label"])

        return image, torch.tensor(label, dtype=torch.long)



def linear_relu(dim_in, dim_out):
  return [nn.Linear(dim_in, dim_out), nn.ReLU(inplace=True)]


class MLP_2_256(nn.Module):

  def __init__(self, input_size, num_classes):
    super(MLP_2_256, self).__init__()
    self.classifier = nn.Sequential(
        *linear_relu(input_size, 256),
        *linear_relu(256, 256),
        *linear_relu(256, 256),
        nn.Linear(256, num_classes),
    )

  def forward(self, x):
    x = x.view(x.size()[0], -1)  
    return self.classifier(x)


# 5. Training & Evaluation Functions
def train(model, loader, f_loss, optimizer, device):
  model.train()
  for inputs, targets in tqdm(loader):
    inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
    optimizer.zero_grad()
    outputs = model(inputs)
    loss = f_loss(outputs, targets)
    loss.backward()
    optimizer.step()


def test(model, loader, f_loss, device):
  model.eval()
  N, tot_loss, correct = 0, 0.0, 0.0
  with torch.no_grad():
    for inputs, targets in tqdm(loader):
      inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
      outputs = model(inputs)
      N += inputs.shape[0]
      tot_loss += inputs.shape[0] * f_loss(outputs, targets).item()
      predicted_targets = outputs.argmax(dim=1)
      correct += (predicted_targets == targets).sum().item()
  return tot_loss / N, correct / N
