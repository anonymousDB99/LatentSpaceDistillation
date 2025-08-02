'''ResNet in PyTorch.

For Pre-activation ResNet, see 'preact_resnet.py'.

Reference:
[1] Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
    Deep Residual Learning for Image Recognition. arXiv:1512.03385
'''
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion*planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet, self).__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.lastlinear = nn.Linear(512*block.expansion, 64)  # learn a smaller dimensional representation of the last layer
        # self.linear = nn.Linear(512*block.expansion, num_classes)
        self.linear = nn.Linear(64, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        fea = out.view(out.size(0), -1)
        las = self.lastlinear(fea) # added for dim. reduction
        out = self.linear(las)
        # return fea, out
        return las, out


def ResNet18(num_classes=10):
    return ResNet(BasicBlock, [2,2,2,2],num_classes)

def ResNet34(num_classes=10):
    return ResNet(BasicBlock, [3,4,6,3],num_classes)

def ResNet50(num_classes=10):
    return ResNet(Bottleneck, [3,4,6,3],num_classes)

def ResNet101(num_classes=10):
    return ResNet(Bottleneck, [3,4,23,3],num_classes)

def ResNet152(num_classes=10):
    return ResNet(Bottleneck, [3,8,36,3],num_classes)



class ResNetDecoder(nn.Module):
    def __init__(self, output_channels=3, input_embedding_dim=64, input_image_size=32):
        super(ResNetDecoder, self).__init__()
        self.output_channels = output_channels
        self.input_image_size = input_image_size

        # Based on the ResNet18 encoder for 32x32 input:
        # Input: 3x32x32
        # conv1: 64x32x32 (stride 1)
        # layer1: 64x32x32 (stride 1)
        # layer2: 128x16x16 (stride 2)
        # layer3: 256x8x8 (stride 2)
        # layer4: 512x4x4 (stride 2)
        # F.avg_pool2d(out, 4): 512x1x1 (if out is 4x4)
        # fea: 512 (flattened)
        # las: 64 (from 512 -> 64 linear layer)

        # We need to project the 64-dim embedding back to 512 channels with 1x1 spatial dimensions.
        self.linear_upsample = nn.Linear(input_embedding_dim, 512 * 1 * 1)
        self.upsample_initial_size = 1 # Spatial size after linear projection and reshape

        # Decoder blocks - each ConvTranspose2d will typically double the spatial dimensions
        # until we reach 32x32.

        # From 1x1 (512 channels) to 4x4 (256 channels)
        # Reversing layer4
        self.deconv_layer4 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=4, padding=0, bias=False), # 1x1 -> 4x4 (kernel 4, stride 4)
            nn.BatchNorm2d(256),
            nn.ReLU(True)
        )
        # From 4x4 (256 channels) to 8x8 (128 channels)
        # Reversing layer3
        self.deconv_layer3 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False), # 4x4 -> 8x8 (kernel 4, stride 2, padding 1 for 2x upsampling)
            nn.BatchNorm2d(128),
            nn.ReLU(True)
        )
        # From 8x8 (128 channels) to 16x16 (64 channels)
        # Reversing layer2
        self.deconv_layer2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False), # 8x8 -> 16x16
            nn.BatchNorm2d(64),
            nn.ReLU(True)
        )
        # From 16x16 (64 channels) to 32x32 (64 channels)
        # Reversing layer1
        self.deconv_layer1 = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1, bias=False), # 16x16 -> 32x32
            nn.BatchNorm2d(64),
            nn.ReLU(True)
        )

        # Final convolutional layer to output the image (e.g., 3 channels)
        # This reverses the initial conv1 and prepares for final output.
        # We need to ensure the final output channels are correct.
        self.final_deconv = nn.Sequential(
            nn.ConvTranspose2d(64, self.output_channels, kernel_size=3, stride=1, padding=1, bias=False), # Stays 32x32, changes channels to 3
            # nn.Sigmoid() # Use Sigmoid to output pixel values between 0 and 1
        )

    def forward(self, x):
        # x is the `las` embedding (B, 64)
        x = self.linear_upsample(x) # Output: Bx512
        x = x.view(x.size(0), 512, self.upsample_initial_size, self.upsample_initial_size) # Reshape to Bx512x1x1

        # Pass through decoder layers
        x = self.deconv_layer4(x)  # Bx512x1x1 -> Bx256x4x4
        x = self.deconv_layer3(x)  # Bx256x4x4 -> Bx128x8x8
        x = self.deconv_layer2(x)  # Bx128x8x8 -> Bx64x16x16
        x = self.deconv_layer1(x)  # Bx64x16x16 -> Bx64x32x32

        # Final deconvolution to reconstruct the image
        x = self.final_deconv(x) # Bx64x32x32 -> Bx3x32x32
        return x


def ResNet18Decoder():
    return ResNetDecoder( output_channels=3, input_embedding_dim=64, input_image_size=32)




def demo():
    net = ResNet18(num_classes=100)
    x,y = net(torch.randn(1,3,32,32))
    print(x.size())
    print(y.size())

# demo()