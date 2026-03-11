import torch.nn as nn
import torch
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """
    ConvBlock：连续两次卷积和 ReLU 激活操作
    """

    def __init__(self, in_channel, out_channel):
        super(ConvBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, out_channel, 3, padding='same')
        self.conv2 = nn.Conv2d(out_channel, out_channel, 3, padding='same')

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        return x


class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        self.conv1 = ConvBlock(3, 32)
        self.conv2 = ConvBlock(32, 64)
        self.conv3 = ConvBlock(64, 128)
        self.conv4 = ConvBlock(128, 256)
        self.conv5 = ConvBlock(256, 512)

        self.conv6 = ConvBlock(768, 256)
        self.conv7 = ConvBlock(384, 128)
        self.conv8 = ConvBlock(192, 64)
        self.conv9 = ConvBlock(96, 32)
        self.conv10 = nn.Conv2d(32, 4, 1)

        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2)

    def forward(self, x):
        l1 = self.conv1(x)  # 3 512*512 -> 32 512*512
        x = self.pool(l1)  # 32 512*512 -> 32 256*256

        l2 = self.conv2(x)  # 32 256*256 -> 64 256*256
        x = self.pool(l2)  # 64 256*256 -> 64 128*128

        l3 = self.conv3(x)  # 64 128*128 -> 128 128*128
        x = self.pool(l3)  # 128 128*128 -> 128 64*64

        l4 = self.conv4(x)  # 128 64*64 -> 256 64*64
        x = self.pool(l4)  # 256 64*64 -> 256 32*32

        x = self.conv5(x)  # 256 32*32 -> 512 32*32

        x = torch.cat((self.up(x), l4), dim=1)  # 512 32*32 -> 768 64*64
        x = self.conv6(x)  # 768 64*64 -> 256 64*64

        x = torch.cat((self.up(x), l3), dim=1)  # 256 64*64 -> 384 128*128
        x = self.conv7(x)  # 384 128*128 -> 128 128*128

        x = torch.cat((self.up(x), l2), dim=1)  # 128 128*128 -> 192 256*256
        x = self.conv8(x)  # 192 256*256 -> 64 256*256

        x = torch.cat((self.up(x), l1), dim=1)  # 64 256*256 -> 96 512*512
        x = self.conv9(x)  # 96 512*512 -> 32 512*512

        x = self.conv10(x)  # 32 512*512 -> 1 512*512
        x = F.sigmoid(x)
        return x


class DownConv(nn.Module):
    """
    DownConv：下采样卷积块
    """

    def __init__(self, in_channel, out_channel):
        super(DownConv, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_channel, momentum=0.99)
        self.conv1 = nn.Conv2d(in_channel, out_channel, 3, padding='same')
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity='relu')  # 类似 he_normal 的方式初始化权重
        self.bn2 = nn.BatchNorm2d(out_channel, momentum=0.99)
        self.conv2 = nn.Conv2d(out_channel, out_channel, 1, padding='same')
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity='relu')
        self.drop = nn.Dropout2d(p=0.02)
        self.pool = nn.AvgPool2d(kernel_size=(2, 2))

    def forward(self, x):
        out = F.relu(self.conv1(self.bn1(x)))
        out = F.relu(self.conv2(self.bn2(out)))
        out = self.drop(out)
        out = self.pool(out)
        return out


class UpConv(nn.Module):
    """
    UpConv：上采样卷积快
    """

    def __init__(self, in_channel, out_channel):
        super(UpConv, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, out_channel, 3, padding='same')
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity='relu')
        self.up = nn.Upsample(scale_factor=2)
        self.conv2 = nn.Conv2d(out_channel, out_channel, 3, padding='same')
        self.drop = nn.Dropout2d(p=0.02)
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity='relu')

    def forward(self, x):
        out = F.relu(self.conv1(x))
        out = self.up(out)  # 上采样，尺寸增大一倍
        out = F.relu(self.conv2(out))
        out = self.drop(out)
        return out


class UNet_new(nn.Module):
    def __init__(self):
        super(UNet_new, self).__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding='same')
        self.pool1 = nn.AvgPool2d(kernel_size=(2, 2))

        self.down_conv1 = DownConv(8, 64)
        self.down_conv2 = DownConv(64, 128)
        self.down_conv3 = DownConv(128, 256)
        self.down_conv4 = DownConv(256, 512)

        self.bn1 = nn.BatchNorm2d(512, momentum=0.99)
        self.conv2 = nn.Conv2d(512, 256, 3, padding='same')

        self.up_conv1 = UpConv(256, 256)
        self.up_conv2 = UpConv(512, 128)
        self.up_conv3 = UpConv(256, 64)
        self.up_conv4 = UpConv(128, 32)

        self.conv3 = nn.Conv2d(32, 16, 3, padding='same')
        self.conv4 = nn.Conv2d(16, 8, 3, padding='same')
        self.conv5 = nn.Conv2d(8, 4, 1, padding='same')

        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv3.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv4.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv5.weight, nonlinearity='relu')

    def forward(self, x):
        x = self.conv1(x)  # 3 512*512 -> 8 512*512
        x = self.pool1(x)  # 8 512*512 -> 8 256*256

        l1 = self.down_conv1(x)  # 8 256*256 -> 64 128*128
        l2 = self.down_conv2(l1)  # 64 128*128 -> 128 64*64
        l3 = self.down_conv3(l2)  # 128 64*64 -> 256 32*32
        x = self.down_conv4(l3)  # 256 32*32 -> 512 16*16

        x = F.relu(self.conv2(self.bn1(x)))  # 512 16*16 -> 256 16*16
        x = F.dropout(x, p=0.02)

        x = self.up_conv1(x)  # 256 16*16 -> 256 32*32
        x = torch.cat((l3, x), dim=1)  # 256 32*32 -> 512 32*32
        x = self.up_conv2(x)  # 512 32*32 -> 128 64*64
        x = torch.cat((l2, x), dim=1)  # 128 64*64 -> 256 64*64
        x = self.up_conv3(x)  # 256 64*64 -> 64 128*128
        x = torch.cat((l1, x), dim=1)  # 64 128*128 -> 128 128*128

        x = self.up_conv4(x)  # 128 128*128 -> 32 256*256

        x = F.relu(self.conv3(x))  # 32 256*256 -> 16 256*256

        x = F.dropout(x, p=0.02)
        x = F.interpolate(x, scale_factor=2)  # 16 256*256 -> 16 512*512
        x = F.relu(self.conv4(x))  # 16 512*512 -> 8 512*512

        x = F.dropout(x, p=0.02)
        x = F.relu(self.conv5(x))  # 8 512*512 -> 4 512*512
        return x
