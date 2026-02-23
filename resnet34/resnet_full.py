import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from torchsummary import summary
from torchvision.models import resnet34,resnet50,resnet18,resnet101,resnet152,ResNet50_Weights
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

class StandardBlock(nn.Module):
  """
  designed for smaller models and cifar resnets
  """
  expansion = 1
  def __init__(self,in_channels,out_channels, stride=1, downsample=None):
    super(StandardBlock,self).__init__()

    self.conv1 = nn.Conv2d(in_channels,out_channels,kernel_size=3,padding=1,stride=stride, bias=False)
    self.bn1 = nn.BatchNorm2d(out_channels)
    self.conv2 = nn.Conv2d(out_channels,out_channels,kernel_size=3,padding=1,stride=1, bias=False)
    self.bn2 = nn.BatchNorm2d(out_channels)
    self.relu = nn.ReLU()

    self.downsample = downsample
  def forward(self,x ):
    id = x

    out = self.conv1(x)
    out = self.bn1(out)
    out = self.relu(out)

    out = self.conv2(out)
    out = self.bn2(out)

    if self.downsample:
      id = self.downsample(x)
    out += id
    out = self.relu(out)

    return out

class BottleneckBlock(nn.Module):
  """
  designed for deeper models
  """
  expansion = 4
  def __init__(self,in_channels,out_channels, stride=1, downsample=None):
    super(BottleneckBlock,self).__init__()

    self.conv1 = nn.Conv2d(in_channels,out_channels,kernel_size=1,bias=False)
    self.bn1 = nn.BatchNorm2d(out_channels)
    self.conv2 = nn.Conv2d(out_channels,out_channels,kernel_size=3,padding=1,stride=stride, bias=False)
    self.bn2 = nn.BatchNorm2d(out_channels)
    self.conv3 = nn.Conv2d(out_channels,out_channels*self.expansion,kernel_size=1,bias=False)
    self.bn3 = nn.BatchNorm2d(out_channels*self.expansion)
    self.relu = nn.ReLU()

    self.downsample = downsample
  def forward(self,x ):
    id = x

    out = self.conv1(x)
    out = self.bn1(out)
    out = self.relu(out)

    out = self.conv2(out)
    out = self.bn2(out)
    out = self.relu(out)

    out = self.conv3(out)
    out = self.bn3(out)

    if self.downsample:
      id = self.downsample(x)
    out += id
    out = self.relu(out)

    return out

class ResNet(nn.Module):

  def __init__(self, block, stages, in_channels=3, num_classes=100):
    super(ResNet, self).__init__()
    # if len(stages) == 4:
    #   cifar_conv = False
    # else:
    #   cifar_conv = True
    # if cifar_conv:
    self.inplanes = 16 # keeps track of how manny channels next block will recieve

    # first layer, modfified according to experiments on cifar10 in paper
    self.conv1 = nn.Sequential(
    nn.Conv2d(in_channels, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False),
    nn.BatchNorm2d(16),
    nn.ReLU())
    # else:
    # self.inplanes = 64
    # self.conv1 = nn.Sequential(
    # nn.Conv2d(in_channels, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False),
    #   nn.BatchNorm2d(64),
    # nn.ReLU(),
    # nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

    # construct layers consisting of basic building blocks according to provided stages
    self.layers = nn.Sequential(*[
        self._build_layer(block, planes, blocks, stride)
        for (planes, blocks, stride) in stages
        ])
    self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    self.fc = nn.Linear(self.inplanes, num_classes)

  def _build_layer(self, block, planes, blocks, stride=1):
    downsample = None
    out_channels = planes * block.expansion # block.expansion is only used for bottleneck blocks as thiers last conv is expanded
    if 1 != stride or self.inplanes != out_channels:
      downsample = nn.Sequential(
          nn.Conv2d(self.inplanes, out_channels, stride=stride, kernel_size=1, bias=False),
          nn.BatchNorm2d(out_channels)
      ) # option B - 1x1 convolition for downsampling skip connection, zero padding can be used as well
    layers = [block(self.inplanes, planes, stride, downsample)]
    self.inplanes = out_channels
    for i in range(1, blocks):
      layers.append(block(self.inplanes, planes))
    return nn.Sequential(*layers)

  def forward(self,x):
    x = self.conv1(x)

    x = self.layers(x)

    x = self.avgpool(x)
    x = x.view(x.size(0), -1)
    x = self.fc(x)

    return x
