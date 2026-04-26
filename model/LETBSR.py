import torch
import torch.nn as nn
import sys
sys.path.append("D:/CDFormer-main-Gong")
from model.diffusion import diffusion
from model.encoder import Encoder_lr, Encoder_gt, denoise
from model.LETBSR_componets import Bottleneck, Head, Tail, AblationBottleneck

from option import args


def calc_params(model):
    from thop import profile
    from thop import clever_format

    inp = torch.randn(1, 3, 256, 256).cuda()
    inp = (inp, inp, True)

    macs, params = profile(model.cuda(), inputs=(inp,))
    macs, params = clever_format([macs, params], "%.3f")
    print(f'Params(M): {params}, FLOPs(G): {macs}')


def make_model(args):
    return LETBSR(args)


class LETBSR(nn.Module):
    def __init__(self,  args):
        super(LETBSR, self).__init__()
        self.timesteps = 5
        self.SR_head = Head()
        self.SR_bottleneck = Bottleneck()
        self.SR_tail = Tail()
        self.feature = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.last_conv = nn.Conv2d(64, 64, 3, 1, 1)

        self.out = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=64, out_channels=48, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.Conv2d(12, 12, 3, padding=1),
            nn.PixelShuffle(2),
        )

        self.degradation_prior = Encoder_gt().cuda()
        self.netG = diffusion.DDPM(denoise=denoise(feats=64, timesteps=self.timesteps),
                                   condition=Encoder_lr(feats=64, scale=int(args.scale[0])),
                                   feats=64,
                                   timesteps=self.timesteps
                                   ).cuda()

        self.img_range = 1.
        rgb_mean = (0.4488, 0.4371, 0.4040)
        self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1).cuda()

    def freeze_module(self, module):
        for param in module.parameters():
            param.requires_grad = False

    def forward(self, x):
        if self.training:

            img = x[0] / 255.
            gt = x[1] / 255.
            diffusion = x[2]

            img = (img - self.mean) * self.img_range
            gt = (gt - self.mean) * self.img_range

            if diffusion == False:
                cdp = self.degradation_prior(img, gt)
                cdp_diff = cdp

                x = self.feature(img)
                x_org = x
                # encode CDP
                sr = self.SR_head(x, cdp)
                sr = self.SR_bottleneck(sr)
                sr = self.SR_tail(sr, cdp)
                sr = self.last_conv(sr)
                sr = sr + x_org
                sr = self.out(sr)

            else:
                # freezen CDP
                self.freeze_module(self.degradation_prior)
                # encode CDP
                cdp = self.degradation_prior(img, gt)
                # generate CDP
                cdp_diff = self.netG(img, cdp)

                x = self.feature(img)
                x_org = x
                # encode CDP
                sr = self.SR_head(x, cdp_diff)
                sr = self.SR_bottleneck(sr)
                sr = self.SR_tail(sr, cdp_diff)
                sr = self.last_conv(sr)
                sr = sr + x_org
                sr = self.out(sr)

            # Anti-normalization
            sr = sr / self.img_range + self.mean
            sr = sr*255
            return cdp, cdp_diff, sr
        else:
            #  normalization (optinal). It makes little difference to the results.
            img = x[0] / 255.
            gt = x[1] / 255.
            diffusion = x[2]

            img = (img - self.mean) * self.img_range
            gt = (gt - self.mean) * self.img_range

            if diffusion == False:
                degradation = self.degradation_prior(img, gt)
                cdp = degradation

                x = self.feature(img)
                x_org = x
                # encode CDP
                sr = self.SR_head(x, cdp)
                sr = self.SR_bottleneck(sr)
                sr = self.SR_tail(sr, cdp)
                sr = self.last_conv(sr)
                sr = sr + x_org
                sr = self.out(sr)
            else:
                cdp_diff = self.netG(img)
                x = self.feature(img)
                x_org = x
                # encode CDP
                sr = self.SR_head(x, cdp_diff)
                sr = self.SR_bottleneck(sr)
                sr = self.SR_tail(sr, cdp_diff)
                sr = self.last_conv(sr)
                sr = sr + x_org
                sr = self.out(sr)

            # Anti-normalization
            sr = sr / self.img_range + self.mean
            sr = sr * 255
            return sr


if __name__ == '__main__':

    # timesteps = 1
    # degradation_prior = Encoder_gt().cuda()
    # denoise = denoise(feats=64, timesteps=timesteps)
    # condition = Encoder_lr(feats=64, scale=int(args.scale[0])).cuda()
    # netG = diffusion.DDPM(denoise=denoise, condition=condition, feats=64, timesteps=timesteps).cuda()

    # calc_params(netG)

    model = LETBSR(args)
    calc_params(model)
