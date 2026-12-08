import torch
from torch import nn

class TinyVgg2(nn.Module):
  def __init__(self, in_channel, hidden_units, output_shape):
    super().__init__()

    self.conv1_1 = nn.Sequential(
                                  nn.Conv2d(in_channels=in_channel, out_channels=hidden_units,kernel_size=3,padding=1, bias=False),
                                  nn.BatchNorm2d(hidden_units),
                                  nn.ReLU(),
                                  nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units,kernel_size=3,padding=1, bias=False),
                                  nn.BatchNorm2d(hidden_units),
                                  nn.ReLU(),
                                  nn.MaxPool2d(kernel_size=2,stride=2)

    )
    self.conv1_2 = nn.Sequential(
                                  nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units,kernel_size=3,padding=1, bias=False),
                                  nn.BatchNorm2d(hidden_units),
                                  nn.ReLU(),
                                  nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units,kernel_size=3,padding=1, bias=False),
                                  nn.BatchNorm2d(hidden_units),
                                  nn.ReLU(),
                                  nn.MaxPool2d(kernel_size=2,stride=2)

    )
    self.Classifier = nn.Sequential(nn.Flatten(),
                                    nn.Linear(in_features=hidden_units*16*16, out_features=output_shape)
    )

  def forward(self, x):
    x = self.Classifier(self.conv1_2(self.conv1_1(x)))
    return x


class TinyVgg(nn.Module):
  def __init__(self, in_channel, hidden_units, output_shape):
    super().__init__()

    self.conv1_1 = nn.Sequential(
                                  nn.Conv2d(in_channels=in_channel, out_channels=hidden_units,kernel_size=3,padding=1),
                                  nn.ReLU(),
                                  nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units,kernel_size=3,padding=1),
                                  nn.ReLU(),
                                  nn.MaxPool2d(kernel_size=2,stride=2)

    )
    self.conv1_2 = nn.Sequential(
                                  nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units,kernel_size=3,padding=1),
                                  nn.ReLU(),
                                  nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units,kernel_size=3,padding=1),
                                  nn.ReLU(),
                                  nn.MaxPool2d(kernel_size=2,stride=2)

    )
    self.Classifier = nn.Sequential(nn.Flatten(),
                                    nn.Linear(in_features=hidden_units*16*16, out_features=output_shape)
    )

  def forward(self, x):
    x = self.Classifier(self.conv1_2(self.conv1_1(x)))
    return x

class Block(nn.Module):
    def __init__(self, depth_in, depth_out, stride):
        super().__init__()

        self.conv1 = nn.Conv2d(depth_in, depth_out, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(depth_out)

        self.conv2 = nn.Conv2d(depth_out, depth_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(depth_out)

        self.relu = nn.ReLU()

        self.downsample = None
        if stride != 1 or depth_in != depth_out:
            self.downsample = nn.Sequential(
                nn.Conv2d(depth_in, depth_out, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(depth_out),
            )

    def forward(self, x):
        copy = x

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))

        if self.downsample is not None:
            copy = self.downsample(copy)

        x = x + copy
        x = self.relu(x)
        return x

class ResNet18(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1= nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.start_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self.make_group(64, 64, 2, 1)
        self.layer2 = self.make_group(64, 128, 2, 2)
        self.layer3 = self.make_group(128, 256, 2, 2)
        self.layer4 = self.make_group(256, 512, 2, 2)
        self.end_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def make_group(self, depth_in, depth_middle, num_blocks, first_stride):
        blocks = []
        first_block = Block(depth_in, depth_middle, first_stride)
        blocks.append(first_block)
        for i in range(num_blocks - 1):
            blocks.append(Block(depth_middle, depth_middle, 1))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.start_pool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.end_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x