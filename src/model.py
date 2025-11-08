# src/model.py
import torch
import torch.nn as nn
import torchvision

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class UNetLite(nn.Module):
    def __init__(self, n_channels=3, n_classes=1, features=[64, 128, 256, 512]):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(2)

        # Down part
        in_ch = n_channels
        for f in features:
            self.downs.append(ConvBlock(in_ch, f))
            in_ch = f

        # Bottleneck
        self.bottleneck = ConvBlock(features[-1], features[-1]*2)

        # Up part
        rev_features = list(reversed(features))
        for idx, f in enumerate(rev_features):
            self.ups.append(nn.ConvTranspose2d((f if idx==0 else f*2), f, kernel_size=2, stride=2))
            self.ups.append(ConvBlock(f*2, f))

        self.final_conv = nn.Conv2d(features[0], n_classes, kernel_size=1)

    def forward(self, x):
        skip_connections = []
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        up_idx = 0
        for i in range(0, len(self.ups), 2):
            trans = self.ups[i]
            conv = self.ups[i+1]
            x = trans(x)
            skip = skip_connections[up_idx]
            up_idx += 1
            # if shapes mismatch due to odd sizes, center crop skip or resize x
            if x.shape[2:] != skip.shape[2:]:
                x = nn.functional.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat((skip, x), dim=1)
            x = conv(x)

        return torch.sigmoid(self.final_conv(x))
