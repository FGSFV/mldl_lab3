from torch import nn


class CustomNet(nn.Module):
    def __init__(self, num_classes=200):
        super(CustomNet, self).__init__()
        self.conv_stack = nn.Sequential(
            # Blocco 1: 3 -> 64 canali
            nn.Conv2d(3, 64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 224 -> 112

            # Blocco 2: 64 -> 128 canali
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 112 -> 56

            # Blocco 3: 128 -> 256 canali
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  # 56 -> 1x1
        )
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.conv_stack(x)
        x = self.flatten(x)
        logits = self.fc1(x)
        return logits