import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .transformer import SGFN, Adaptive_Channel_Attention_and_cnnSpatial, Adaptive_Spatial_Attention_and_cnnChannel
from timm.models.layers import DropPath
from einops import rearrange


def nonlinearity(x):
    # swish
    return x * torch.sigmoid(x)


def Normalize(in_channels, num_groups=32):
    return torch.nn.GroupNorm(num_groups=num_groups, num_channels=in_channels, eps=1e-6, affine=True)


class LinearAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x)
        q, k, v = rearrange(qkv, 'b (qkv heads c) h w -> qkv b heads c (h w)', heads=self.heads, qkv=3)
        k = k.softmax(dim=-1)
        context = torch.einsum('bhdn,bhen->bhde', k, v)
        out = torch.einsum('bhde,bhdn->bhen', context, q)
        out = rearrange(out, 'b heads c (h w) -> b (heads c) h w', heads=self.heads, h=h, w=w)

        out = x * torch.sigmoid(out)
        return out


class ChannelLinearAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x)
        q, k, v = rearrange(qkv, 'b (qkv heads c) h w -> qkv b heads (h w) c', heads=self.heads, qkv=3)
        k = k.softmax(dim=-1)
        context = torch.einsum('bhnc,bhnc->bhde', k, v)
        out = torch.einsum('bhde,bhdn->bhen', context, q)
        out = rearrange(out, 'b heads c (h w) -> b (heads c) h w', heads=self.heads, h=h, w=w)

        out = x * torch.sigmoid(out)
        return out


class CAB(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=3, padding=1)
        )

        self.CA = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.head(x)
        h = x
        x = self.CA(x)
        return h * x


class FiLM(nn.Module):
    def __init__(self, in_channels, cond_dim, spatial=False):
        super().__init__()
        self.spatial = spatial
        if spatial:
            self.gen = nn.Conv2d(cond_dim, 2 * in_channels, kernel_size=3, padding=1)
        else:
            self.gen = nn.Sequential(
                nn.Linear(cond_dim, 2 * in_channels),
                nn.ReLU(inplace=True),
                nn.Linear(2 * in_channels, 2 * in_channels),
            )

        self.gamma_bias = nn.Parameter(torch.zeros(1, in_channels, 1, 1))
        self.beta_bias = nn.Parameter(torch.zeros(1, in_channels, 1, 1))

    def forward(self, x, cond):
        B, C, H, W = x.shape

        if self.spatial:
            g = self.gen(cond)
            gamma, beta = torch.chunk(g, 2, dim=1)
        else:
            if cond.dim() == 4:
                cond = F.adaptive_avg_pool2d(cond, 1).flatten(1)
            g = self.gen(cond)
            gamma, beta = g[:, :C], g[:, C:]
            gamma = gamma.view(B, C, 1, 1)
            beta = beta.view(B, C, 1, 1)
        gamma = 1.0 + 0.5 * torch.tanh(gamma) + self.gamma_bias
        beta = 0.5 * torch.tanh(beta) + self.beta_bias
        return gamma * x + beta


class ResnetBlock(nn.Module):
    def __init__(self, *, in_channels, out_channels=None, conv_shortcut=False,
                 dropout):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.norm1 = Normalize(in_channels)
        self.conv1 = torch.nn.Conv2d(in_channels,
                                     out_channels,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1)
        self.norm2 = Normalize(out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = torch.nn.Conv2d(out_channels,
                                     out_channels,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = torch.nn.Conv2d(in_channels,
                                                     out_channels,
                                                     kernel_size=3,
                                                     stride=1,
                                                     padding=1)
            else:
                self.nin_shortcut = torch.nn.Conv2d(in_channels,
                                                    out_channels,
                                                    kernel_size=1,
                                                    stride=1,
                                                    padding=0)

    def forward(self, x: torch.Tensor):
        h = x
        h = self.norm1(h)
        h = nonlinearity(h)
        h = self.conv1(h)

        h = self.norm2(h)
        h = nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)

        return x + h


class RefineBlock(nn.Module):
    def __init__(self, in_channels, out_channels, heads):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads

        self.channel_rescale = Adjuster(in_channels, out_channels)
        self.prior_inject = FiLM(out_channels, 256)

        self.linear_branch = LinearAttention(self.out_channels, self.heads, self.out_channels // self.heads)
        self.CA_branch = CAB(out_channels)

        self.channel_weight = nn.Sequential(
            nn.Conv2d(256, out_channels, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, 1),
            nn.Sigmoid()
        )

        self.spatial_weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, 1),
            nn.Sigmoid()
        )

        self.res = ResnetBlock(in_channels=out_channels, out_channels=out_channels, dropout=0.01)

    def forward(self, x,  cond):
        x = self.channel_rescale(x)
        h = x
        x = self.prior_inject(x, cond)

        spatial_branch = self.linear_branch(x)
        channel_branch = self.CA_branch(x)

        cond = cond.unsqueeze(-1).unsqueeze(-1)
        channel_weight = self.channel_weight(cond)
        spatial_weight = self.spatial_weight(x)
        spatial_branch = spatial_branch * spatial_weight
        channel_branch = channel_branch * channel_weight
        x = channel_branch + spatial_branch

        x = self.res(x)
        x = x + h
        return x


class Adjuster(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Conv2d(in_channels, out_channels, 3, 1, 1)

    def forward(self, x):
        h = self.conv(x)
        return h


class Head(nn.Module):
    def __init__(self, ch=64, ch_mul=(1, 1.5, 2)):
        super().__init__()
        self.ch_based = ch
        self.in_ch_mul = (1,) + ch_mul
        self.out_ch_mul = ch_mul
        self.num_level = len(ch_mul)
        self.level = nn.ModuleList()

        for i in range(self.num_level):
            down = RefineBlock(int(self.ch_based * self.in_ch_mul[i]), int(self.ch_based * self.out_ch_mul[i]), 2 ** i)
            self.level.append(down)

        self.out_norm = Normalize(self.ch_based * self.out_ch_mul[-1])
        self.out_conv = nn.Conv2d(
            in_channels=self.ch_based * self.out_ch_mul[-1],
            out_channels=self.ch_based * self.out_ch_mul[-1],
            kernel_size=3,
            stride=1,
            padding=1
        )

    def forward(self, x, cdp):
        for i in range(self.num_level):
            x = self.level[i](x, cdp)

        x = self.out_norm(x)
        x = self.out_conv(x)
        return x


class Tail(nn.Module):
    def __init__(self, ch=64, ch_mul=(1, 1.5, 2)):
        super().__init__()
        self.ch_based = ch
        self.ch_mul = ch_mul
        self.in_ch_mul = ch_mul[::-1]
        self.out_ch_mul = tuple(self.in_ch_mul[1:]) + (1,)
        self.num_level = len(self.ch_mul)
        self.level = nn.ModuleList()

        # recovery
        self.recover_conv = nn.Conv2d(
            in_channels=int(self.ch_based * self.ch_mul[-1]),
            out_channels=int(self.ch_based * self.ch_mul[-1]),
            kernel_size=3,
            stride=1,
            padding=1
        )

        for i in range(self.num_level):
            up = RefineBlock(int(self.ch_based * self.in_ch_mul[i]), int(self.ch_based * self.out_ch_mul[i]), 2 ** (2 - i))
            self.level.append(up)

        # out
        self.out_norm = Normalize(self.out_ch_mul[-1] * self.ch_based)
        self.out_conv = nn.Conv2d(
            in_channels=self.ch_based * self.out_ch_mul[-1],
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1
        )

    def forward(self, x, cdp):
        x = self.recover_conv(x)
        for i in range(self.num_level):
            x = self.level[i](x, cdp)

        x = self.out_norm(x)
        x = self.out_conv(x)
        return x


class BottleBlock(nn.Module):
    def __init__(self, dim, num_heads, reso=64, split_size=[2,4],shift_size=[1,2], expansion_factor=4., qkv_bias=False, qk_scale=None, drop=0.,
                 attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, rg_idx=0, b_idx=0):
        super().__init__()

        self.norm1 = norm_layer(dim)

        if b_idx % 2 == 0:
            self.attn = Adaptive_Spatial_Attention_and_cnnChannel(
                dim, num_heads=num_heads, reso=reso, split_size=split_size, shift_size=shift_size, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop, attn_drop=attn_drop, rg_idx=rg_idx, b_idx=b_idx
            )
        else:
            self.attn = Adaptive_Channel_Attention_and_cnnSpatial(
                dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop,
                proj_drop=drop
            )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        ffn_hidden_dim = int(dim * expansion_factor)
        self.ffn = SGFN(in_features=dim, hidden_features=ffn_hidden_dim, out_features=dim, act_layer=act_layer)
        self.norm2 = norm_layer(dim)

    def forward(self, x, x_size):
        """
        Input: x: (B, H*W, C), x_size: (H, W)
        Output: x: (B, H*W, C)
        """
        H, W = x_size
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        x = x + self.drop_path(self.ffn(self.norm2(x), H, W))

        return x


class TexRB_new_two_ablation(nn.Module):
    def __init__(self, dim, num_heads, reso=64, split_size=[2,4],shift_size=[1,2], expansion_factor=4., qkv_bias=False, qk_scale=None, drop=0.,
                 attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, rg_idx=0, b_idx=0):
        super().__init__()

        self.norm1 = norm_layer(dim)

        if b_idx % 2 == 0:
            self.attn = Adaptive_Spatial_Attention_and_cnnChannel(
                dim, num_heads=num_heads, reso=reso, split_size=split_size, shift_size=shift_size, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop, attn_drop=attn_drop, rg_idx=rg_idx, b_idx=b_idx
            )
        else:
            self.attn = Adaptive_Channel_Attention_and_cnnSpatial(
                dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop,
                proj_drop=drop
            )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        ffn_hidden_dim = int(dim * expansion_factor)
        self.ffn = SGFN(in_features=dim, hidden_features=ffn_hidden_dim, out_features=dim, act_layer=act_layer)
        self.norm2 = norm_layer(dim)

        self.refine = RefineBlock(128, 128, 8)

    def forward(self, x, x_size, cdp):
        """
        Input: x: (B, H*W, C), x_size: (H, W)
        Output: x: (B, H*W, C)
        """
        H, W = x_size
        x = rearrange(x, "b (h w) c -> b c h w", h=H, w=W)
        x = self.refine(x, cdp)
        x = rearrange(x, "b c h w -> b (h w) c")

        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        x = x + self.drop_path(self.ffn(self.norm2(x), H, W))

        return x


class ResidualGroup(nn.Module):
    """ ResidualGroup
    Args:
        dim (int): Number of input channels.
        reso (int): Input resolution.
        num_heads (int): Number of attention heads.
        split_size (tuple(int)): Height and Width of spatial window.
        expansion_factor (float): Ratio of ffn hidden dim to embedding dim.
        qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None): Override default qk scale of head_dim ** -0.5 if set. Default: None
        drop (float): Dropout rate. Default: 0
        attn_drop(float): Attention dropout rate. Default: 0
        drop_paths (float | None): Stochastic depth rate.
        act_layer (nn.Module): Activation layer. Default: nn.GELU
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm
        depth (int): Number of dual aggregation Transformer blocks in residual group.
        use_chk (bool): Whether to use checkpointing to save memory.
        resi_connection: The convolutional block before residual connection. '1conv'/'3conv'
    """
    def __init__(   self,
                    dim,
                    reso,
                    num_heads,
                    split_size=[2,4],
                    expansion_factor=4.,
                    qkv_bias=False,
                    qk_scale=None,
                    drop=0.,
                    attn_drop=0.,
                    drop_paths=None,
                    act_layer=nn.GELU,
                    norm_layer=nn.LayerNorm,
                    depth=4,
                    use_chk=False,
                    rg_idx=0):
        super().__init__()
        self.use_chk = use_chk
        self.reso = reso
        self.blocks = nn.ModuleList([
        BottleBlock(
            dim=dim,
            num_heads=num_heads,
            reso=reso,
            split_size=split_size,
            shift_size=[split_size[0]//2, split_size[1]//2],
            expansion_factor=expansion_factor,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_paths[i],
            act_layer=act_layer,
            norm_layer=norm_layer,
            rg_idx=rg_idx,
            b_idx=i,
            )for i in range(depth)])
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x, x_size):
        """
        Input: x: (B, H*W, C), x_size: (H, W)
        Output: x: (B, H*W, C)
        """
        H, W = x_size
        res = x
        for blk in self.blocks:
            x = blk(x, x_size)
        x = rearrange(x, "b (h w) c -> b c h w", h=H, w=W)
        x = self.conv(x)
        x = rearrange(x, "b c h w -> b (h w) c")
        x = res + x

        return x


class Bottleneck(nn.Module):
    def __init__(self,
                img_size=64,
                embed_dim=128,
                split_size=(8, 32),
                depth=(4, 4, 4),
                num_heads=(8, 8, 8),
                expansion_factor=4.,
                qkv_bias=True,
                qk_scale=None,
                drop_rate=0.,
                attn_drop_rate=0.,
                drop_path_rate=0.1,
                act_layer=nn.GELU,
                norm_layer=nn.LayerNorm,
                use_chk=False,
                ):

        super().__init__()

        self.num_layers = len(depth)
        heads = num_heads
        self.norm1 = nn.LayerNorm(embed_dim)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, np.sum(depth))]  # stochastic depth decay rule

        self.layers = nn.ModuleList()
        for i in range(self.num_layers):
            layer = ResidualGroup(
                dim=embed_dim,
                num_heads=heads[i],
                reso=img_size,
                split_size=split_size,
                expansion_factor=expansion_factor,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_paths=dpr[sum(depth[:i]):sum(depth[:i + 1])],
                act_layer=act_layer,
                norm_layer=norm_layer,
                depth=depth[i],
                use_chk=use_chk,
                rg_idx=i)
            self.layers.append(layer)

        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        h = x
        B, C, H, W = x.shape
        x_shape = (H, W)
        x = rearrange(x, "b c h w -> b (h w) c")
        x = self.norm1(x)
        for blk in self.layers:
            x = blk(x, x_shape)
        x = self.norm2(x)
        x = rearrange(x, "b (h w) c -> b c h w", h=H, w=W)
        x = x + h
        return x


class AblationBottleneck(nn.Module):
    def __init__(self,
                img_size=64,
                embed_dim=128,
                split_size=(8, 32),
                depth=(4, 4, 4),
                num_heads=(8, 8, 8),
                expansion_factor=4.,
                qkv_bias=True,
                qk_scale=None,
                drop_rate=0.,
                attn_drop_rate=0.,
                drop_path_rate=0.1,
                act_layer=nn.GELU,
                norm_layer=nn.LayerNorm,
                use_chk=False,
                ):

        super().__init__()

        self.num_layers = len(depth)
        heads = num_heads
        self.norm1 = nn.LayerNorm(embed_dim)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, np.sum(depth))]  # stochastic depth decay rule

        self.layers = nn.ModuleList()
        for i in range(self.num_layers):
            layer = ResidualGroup(
                dim=embed_dim,
                num_heads=heads[i],
                reso=img_size,
                split_size=split_size,
                expansion_factor=expansion_factor,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_paths=dpr[sum(depth[:i]):sum(depth[:i + 1])],
                act_layer=act_layer,
                norm_layer=norm_layer,
                depth=depth[i],
                use_chk=use_chk,
                rg_idx=i)
            self.layers.append(layer)

        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x, cdp):
        h = x
        B, C, H, W = x.shape
        x_shape = (H, W)
        x = rearrange(x, "b c h w -> b (h w) c")
        x = self.norm1(x)
        for blk in self.layers:
            x = blk(x, x_shape, cdp)
        x = self.norm2(x)
        x = rearrange(x, "b (h w) c -> b c h w", h=H, w=W)
        x = x + h
        return x

