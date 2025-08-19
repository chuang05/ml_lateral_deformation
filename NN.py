# -*- coding: UTF-8 -*-
# Do not delete the following import lines

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader,Subset,random_split
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.metrics import r2_score
import scipy.io
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from torch.utils.data import Dataset, DataLoader, Subset
import torch
import matplotlib.ticker as ticker
from matplotlib.ticker import FuncFormatter
import matplotlib.font_manager as fm



mat_data = scipy.io.loadmat(r'D:\DL\ALS.mat')
data_inputs = mat_data['bianliang_data']
data_outputs = mat_data['psbnn_2_data']

in_scaler = MinMaxScaler()
out_scaler= MinMaxScaler()
data_inputs = in_scaler.fit_transform(data_inputs)
data_outputs = out_scaler.fit_transform(data_outputs)

class MyDataset(Dataset):
    def __init__(self, inputs, outputs):
        self.X = torch.from_numpy(inputs)
        self.Y = torch.from_numpy(outputs)
        self.Len = len(inputs)
    def __getitem__(self, item):
        return self.X[item], self.Y[item]
    def __len__(self):
        return self.Len

data = MyDataset(data_inputs, data_outputs)
dataset_size = len(data)
train_size = int(0.8 * dataset_size)
val_size = int(0.1 * dataset_size)
test_size = dataset_size - train_size - val_size

train_indices = range(0, train_size)
val_indices = range(train_size, train_size + val_size)
test_indices = range(train_size + val_size, dataset_size)
train_data = Subset(data,train_indices)
val_data = Subset(data,val_indices)
test_data = Subset(data,test_indices)

train_loader = DataLoader(train_data, batch_size=500 , shuffle=True, drop_last=False,num_workers=0)
val_loader = DataLoader(val_data, batch_size=500 , shuffle=True, drop_last=False,num_workers=0)
test_loader = DataLoader(test_data, batch_size=500 , shuffle=True, drop_last=False,num_workers=0)


class PRnn2_Net(nn.Module):
    def __init__(self):
        super(PRnn2_Net, self).__init__()

        self.fc1 = nn.Linear(26,650)
        self.fc2 = nn.Linear(650, 650)
        self.fc3 = nn.Linear(650, 650)
        self.fc4 = nn.Linear(650, 650)
        self.fc5 = nn.Linear(650, 10)
        self.leaky_relu = nn.LeakyReLU(0.1)

        self.fc1_scaler = nn.BatchNorm1d(650)
        self.fc2_scaler = nn.BatchNorm1d(650)
        self.fc3_scaler = nn.BatchNorm1d(650)
        self.fc4_scaler = nn.BatchNorm1d(650)

        self.dropout1 = nn.Dropout(p=0.06)
        self.dropout2 = nn.Dropout(p=0.07)
        self.dropout3 = nn.Dropout(p=0.08)
        self.dropout4 = nn.Dropout(p=0.09)

    def forward(self, x):
        x = self.leaky_relu(self.fc1_scaler(self.fc1(x)))
        x = self.dropout1(x)
        x = self.leaky_relu(self.fc2_scaler(self.fc2(x)))
        x = self.dropout2(x)
        x = self.leaky_relu(self.fc3_scaler(self.fc3(x)))
        x = self.dropout3(x)
        x = self.leaky_relu(self.fc4_scaler(self.fc4(x)))
        x = self.dropout4(x)
        x = self.fc5(x)

        return x

model = PRnn2_Net()
optimizer = optim.Adam(model.parameters(),lr=0.02)
loss_func = nn.MSELoss()

num_epochs = 450
train_losses = []
val_losses = []
best_val_loss = float('inf')
best_model = None
for epoch in range(num_epochs):
    train_loss = 0.0
    val_loss = 0.0

    model.train()
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs.float())
        loss = loss_func(outputs, labels.float())
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * inputs.size(0)
    train_loss /= len(train_loader.dataset)
    train_losses.append(train_loss)

    model.eval()
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs.float())
            loss = loss_func(outputs, labels.float())
            val_loss += loss.item() * inputs.size(0)
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model = model.state_dict()

    # Initialize a variable to count the number of learning rate adjustments
    num_lr_adjustments = 0
    # Adjust learning rate every 100 epochs, up to 2 times
    if (epoch + 1) % 100 == 0 and num_lr_adjustments < 7:
        for param_group in optimizer.param_groups:
            param_group['lr'] *= 0.3
        num_lr_adjustments += 1

    print('Epoch [{}/{}], Train Loss: {:.7f}, Val Loss: {:.7f}' . format(epoch + 1, num_epochs, train_loss,val_loss))  # 调整

plt.figure(figsize=(8, 6))
plt.plot(train_losses, label='Train Loss', color='black',linewidth=2.3)
plt.plot(val_losses, label='Val Loss', color='red',linewidth=2.3)
plt.xlabel('Epoch', fontsize=28, fontname='Times New Roman')
plt.ylabel('Loss', fontsize=28, fontname='Times New Roman')

plt.gca().xaxis.set_minor_locator(ticker.NullLocator())
plt.gca().yaxis.set_minor_locator(ticker.NullLocator())
plt.xticks(fontsize=24, fontname='Times New Roman')
plt.yticks(fontsize=24, fontname='Times New Roman')
plt.gca().xaxis.set_major_locator(plt.MultipleLocator(100))
plt.yscale('log')
ax = plt.gca()
ax.tick_params(axis='both', which='major', width=2)
ax.spines['top'].set_linewidth(2.5)
ax.spines['right'].set_linewidth(2.5)
ax.spines['bottom'].set_linewidth(2.5)
ax.spines['left'].set_linewidth(2.5)
font_properties = fm.FontProperties(fname=fm.findfont(fm.FontProperties(family='Times New Roman')), size=22)
plt.legend(frameon=False, prop=font_properties, loc='best')

plt.subplots_adjust(left=0.15, right=0.90, top=0.90, bottom=0.15)
plt.savefig('D:/DL/PR-loss', dpi=600)
plt.show()


torch.save(best_model, 'DL-PR.pt')
mynet = PRnn2_Net()
mynet.load_state_dict(torch.load('DL-PR.pt'))
mynet.eval()

def mean_relative_error(y_pred, y_true):
    return torch.mean(torch.abs((y_pred - y_true) / y_true))
def relative_error(y_pred, y_true):
    return torch.abs((y_pred - y_true) / y_true)
def accuracy(y_pred, y_true, threshold=0.1):
    error = relative_error(y_pred, y_true)
    num_correct = torch.sum(error < threshold)
    return float(num_correct) / len(y_true)

#=============Train==============

with torch.no_grad():
    train_loss = 0.0
    num_right = 0
    y_true = []
    y_pred = []
    for inputs, labels in train_loader:
        outputs = mynet(inputs.float())
        outputs = torch.from_numpy(out_scaler.inverse_transform(outputs))
        labels = torch.from_numpy(out_scaler.inverse_transform(labels))
        pre_loss = mean_relative_error(outputs, labels)
        acc = accuracy(outputs, labels)
        train_loss += pre_loss.item()
        num_right += int(acc * len(labels))
        y_true.extend(labels.tolist())
        y_pred.extend(outputs.tolist())

train_loss /= len(train_loader)
acc_lv = num_right / len(train_loader.dataset)/10
r2 = r2_score(y_true, y_pred)
print('PR_Training MRE: {:.7f}'.format(train_loss*100),'%')
print('PR_Training Accuracy: {:.7f}'.format(acc_lv*100),'%')
print('PR_Training R2: {:.7f}'.format(r2))


#=============Test==============

with torch.no_grad():
    test_loss = 0.0
    num_right = 0
    y_true = []
    y_pred = []
    for inputs, labels in test_loader:
        outputs = mynet(inputs.float())
        outputs = torch.from_numpy(out_scaler.inverse_transform(outputs))
        labels = torch.from_numpy(out_scaler.inverse_transform(labels))
        pre_loss = mean_relative_error(outputs, labels)
        acc = accuracy(outputs, labels)
        test_loss += pre_loss.item()
        num_right += int(acc * len(labels))
        y_true.extend(labels.tolist())
        y_pred.extend(outputs.tolist())

test_loss /= len(test_loader)
acc_lv = num_right / len(test_loader.dataset)/10
r2 = r2_score(y_true, y_pred)
print('PR_Testing MRE: {:.7f}'.format(train_loss*100),'%')
print('PR_Testing Accuracy: {:.7f}'.format(acc_lv*100),'%')
print('PR_Testing R2: {:.7f}'.format(r2))


#======= Scatter plot of predicted values vs. true values on the training set  ==========
mynet.eval()
with torch.no_grad():
    train_outputs = []
    train_labels = []
    for inputs, labels in train_loader:
        outputs = mynet(inputs.float())
        outputs = torch.from_numpy(out_scaler.inverse_transform(outputs))
        labels = torch.from_numpy(out_scaler.inverse_transform(labels))
        train_outputs.append(outputs)
        train_labels.append(labels)
    train_outputs = torch.cat(train_outputs, dim=0).numpy()
    train_labels = torch.cat(train_labels, dim=0).numpy()

plt.figure(figsize=(7, 6))
plt.scatter(train_labels, train_outputs, s=8, color='black', alpha=0.1, edgecolor='none', label='Train Data')
plt.plot(train_labels, train_labels, color='red', label='Ideal Line')
plt.title('PR_Train-Predictions vs Ground Truth')
plt.xlabel('True: v', fontsize=26, fontname='Times New Roman')
plt.ylabel('Predicted: v', fontsize=26, fontname='Times New Roman')
plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(0.5))
plt.gca().yaxis.set_major_locator(ticker.MultipleLocator(0.5))
plt.gca().xaxis.set_minor_locator(ticker.NullLocator())
plt.gca().yaxis.set_minor_locator(ticker.NullLocator())
plt.xticks(fontsize=24, fontname='Times New Roman')
plt.yticks(fontsize=24, fontname='Times New Roman')
ax = plt.gca()
ax.tick_params(axis='both', which='major', width=2)
ax.spines['top'].set_linewidth(2.5)
ax.spines['right'].set_linewidth(2.5)
ax.spines['bottom'].set_linewidth(2.5)
ax.spines['left'].set_linewidth(2.5)
plt.subplots_adjust(left=0.18, right=0.98, top=0.95, bottom=0.15)
plt.savefig('D:/DL/PR-train', dpi=600)
plt.show()


#======= Scatter plot of predicted values vs. true values on the Testing set  ==========
mynet.eval()
with torch.no_grad():
    test_outputs = []
    test_labels = []
    for inputs, labels in test_loader:
        outputs = mynet(inputs.float())
        outputs = torch.from_numpy(out_scaler.inverse_transform(outputs))
        labels = torch.from_numpy(out_scaler.inverse_transform(labels))
        test_outputs.append(outputs)
        test_labels.append(labels)
    test_outputs = torch.cat(test_outputs, dim=0).numpy()
    test_labels = torch.cat(test_labels, dim=0).numpy()

plt.figure(figsize=(7, 6))
plt.scatter(test_labels, test_outputs, s=8, color='black', alpha=0.1, edgecolor='none', label='Train Data')
plt.plot(test_labels, test_labels, color='red', label='Ideal Line')
plt.xlabel('True: v', fontsize=26, fontname='Times New Roman')
plt.ylabel('Predicted: v', fontsize=26, fontname='Times New Roman')
plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(0.5))
plt.gca().yaxis.set_major_locator(ticker.MultipleLocator(0.5))
plt.gca().xaxis.set_minor_locator(ticker.NullLocator())
plt.gca().yaxis.set_minor_locator(ticker.NullLocator())
plt.xticks(fontsize=24, fontname='Times New Roman')
plt.yticks(fontsize=24, fontname='Times New Roman')
ax = plt.gca()
ax.tick_params(axis='both', which='major', width=2)
ax.spines['top'].set_linewidth(2.5)
ax.spines['right'].set_linewidth(2.5)
ax.spines['bottom'].set_linewidth(2.5)
ax.spines['left'].set_linewidth(2.5)
plt.subplots_adjust(left=0.18, right=0.98, top=0.95, bottom=0.15)
plt.savefig('D:/DL/PR-test', dpi=600)
plt.show()


