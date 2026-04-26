import torch
import torch.nn as nn
from model.LETBSR_componets import ResnetBlock, LinearAttention


class Encoder_lr(nn.Module):
    def __init__(self, feats=64, scale=4):
        super(Encoder_lr, self).__init__()
        self.scale = scale
        self.feats = nn.Sequential(
            nn.Conv2d(3, feats, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, True),
        )

        self.C_Unet = Unet(feats)

        self.C_adjust = nn.Sequential(
            nn.Conv2d(feats, feats * 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(feats * 2),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(feats * 2, feats * 4, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(feats * 4),
            nn.LeakyReLU(0.1, True),
            nn.AdaptiveAvgPool2d(1)
        )
        self.mlp = nn.Sequential(
            nn.Linear(feats * 4, feats * 4),
            nn.LeakyReLU(0.1, True),
            nn.Linear(feats * 4, feats * 4),
            nn.LeakyReLU(0.1, True)
        )

    def forward(self, x):
        fea = self.feats(x)
        fea = self.C_Unet(fea)
        fea = self.C_adjust(fea).squeeze(-1).squeeze(-1)
        fea1 = self.mlp(fea)
        return fea1


class Encoder_gt(nn.Module):
    def __init__(self, feats=64, scale=4):
        super(Encoder_gt, self).__init__()
        if scale == 2:
            in_dim = 15
        elif scale == 3:
            in_dim = 30
        elif scale == 4:
            in_dim = 51
        else:
            print('Upscale error!!!!')

        self.D = nn.Sequential(
            nn.Conv2d(in_dim, feats, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, True),
        )

        self.D_Unet = Unet(feats)
        self.D_adjust = nn.Sequential(
            nn.Conv2d(feats, feats * 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(feats * 2, feats * 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(feats * 2, feats * 4, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, True),
            nn.AdaptiveAvgPool2d(1)
        )

        self.C = nn.Sequential(
            nn.Conv2d(3, feats, kernel_size=7, stride=7, padding=0),
            nn.LeakyReLU(0.1, True),
        )

        self.C_Unet = Unet(feats)
        self.C_adjust = nn.Sequential(
            nn.Conv2d(feats, feats*2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(feats*2),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(feats*2, feats*4, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(feats*4),
            nn.LeakyReLU(0.1, True),
            nn.AdaptiveAvgPool2d(1)
        )

        self.mlp = nn.Sequential(
            nn.Linear(feats * 4 * 2, feats * 4),
            nn.LeakyReLU(0.1, True),
            nn.Linear(feats * 4, feats * 4),
            nn.LeakyReLU(0.1, True),
            nn.Linear(feats * 4, feats * 4),
            nn.LeakyReLU(0.1, True),
            nn.Linear(feats * 4, feats * 4),
            nn.LeakyReLU(0.1, True)
        )

        self.pixel_unshuffle = nn.PixelUnshuffle(scale)

    def forward(self, x, gt):
        gt0 = self.pixel_unshuffle(gt)
        x = torch.cat([x, gt0], dim=1)

        x1 = self.D(x)
        x1 = self.D_Unet(x1)
        x1 = self.D_adjust(x1).squeeze(-1).squeeze(-1)

        x2 = self.C(gt)
        x2 = self.C_Unet(x2)
        x2 = self.C_adjust(x2).squeeze(-1).squeeze(-1)
        fea = self.mlp(torch.cat([x1, x2], dim=1))

        return fea


class denoise(nn.Module):
    def __init__(self, feats=64, timesteps=5):
        super(denoise, self).__init__()
        self.max_period = timesteps*10

        self.head = nn.Sequential(
            nn.Linear(feats * 4 * 2 + 1, feats * 4),
            nn.LeakyReLU(0.1, True),
        )

        self.mlp = nn.Sequential(
            nn.Linear(feats*4, feats*4),
            nn.LeakyReLU(0.1, True),
            nn.Linear(feats*4, feats*4),
            nn.LeakyReLU(0.1, True),
            nn.Linear(feats*4, feats*4),
            nn.LeakyReLU(0.1, True),
            nn.Linear(feats*4, feats*4),
            nn.LeakyReLU(0.1, True),
        )

        self.project = nn.Sequential(
            nn.Linear(feats * 4, feats * 4),
            nn.LeakyReLU(0.1, True),
        )

    def forward(self, x, t, c):
        t = t.float()
        t = t / self.max_period
        t = t.view(-1, 1)
        fea = self.head(torch.cat([x, t, c], dim=1))
        h = fea
        fea = self.mlp(fea)
        fea = fea + h
        fea = self.project(fea)
        return fea



class CBAMChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.fc(self.avg_pool(x))
        max_ = self.fc(self.max_pool(x))
        out = avg + max_
        return x * self.sigmoid(out)


class CBAMSpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x_org = x
        avg = torch.mean(x, dim=1, keepdim=True)
        max_ = torch.max(x, dim=1, keepdim=True)[0]
        x = torch.cat([avg, max_], dim=1)
        x = self.conv(x)
        return x_org * self.sigmoid(x)


class Unet(nn.Module):
    def __init__(self, feats=64):
        super(Unet, self).__init__()
        self.down = nn.ModuleList([
            nn.Sequential(
                ResnetBlock(in_channels=feats, out_channels=feats, dropout=0.01),
                LinearAttention(feats, heads=1, dim_head=feats // 1),
            ),

            nn.Sequential(
                ResnetBlock(in_channels=feats, out_channels=feats, dropout=0.01),
                LinearAttention(feats, heads=2, dim_head=feats // 2),

            ),
            nn.Sequential(
                ResnetBlock(in_channels=feats, out_channels=feats, dropout=0.01),
                LinearAttention(feats, heads=4, dim_head=feats // 4)
            ),
        ])

        self.bottleneck = nn.Sequential(
            CBAMChannelAttention(feats),
            CBAMSpatialAttention(),
        )

        self.up = nn.ModuleList([
            nn.Sequential(
                ResnetBlock(in_channels=feats, out_channels=feats, dropout=0.01),
                LinearAttention(feats, heads=4, dim_head=feats // 4),
            ),
            nn.Sequential(
                ResnetBlock(in_channels=feats, out_channels=feats, dropout=0.01),
                LinearAttention(feats, heads=2, dim_head=feats // 2),
            ),
            nn.Sequential(
                ResnetBlock(in_channels=feats, out_channels=feats, dropout=0.01),
                LinearAttention(feats, heads=1, dim_head=feats // 1)
            ),
        ])

    def forward(self, x):
        x_origin = x
        x1 = self.down[0](x)
        x2 = self.down[1](x1)
        x3 = self.down[2](x2)

        x = self.bottleneck(x3)

        x = self.up[0](x)
        x = self.up[1](x + x2)
        x = self.up[2](x + x1)
        x = x + x_origin
        return x


if __name__ == '__main__':
    model = Encoder_lr()
    x = torch.randn(4, 3, 64, 64)
    y = model(x)
    print(y.shape)

