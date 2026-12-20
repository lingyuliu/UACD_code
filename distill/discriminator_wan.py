import torch.nn as nn
import torch.nn.functional as F
from diffusers.utils import logging
import torch

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class DiscriminatorHead(nn.Module):

    def __init__(self, input_channel, output_channel=1):
        super().__init__()
        inner_channel = 1024
        self.inner_channel = inner_channel
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channel, inner_channel, 1, 1, 0),
            nn.GroupNorm(32, inner_channel),
            nn.LeakyReLU(
                inplace=True
            ),  # use LeakyReLu instead of GELU shown in the paper to save memory
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(inner_channel, inner_channel, 1, 1, 0),
            nn.GroupNorm(32, inner_channel),
            nn.LeakyReLU(
                inplace=True
            ),  # use LeakyReLu instead of GELU shown in the paper to save memory
        )

        self.conv_out = nn.Conv2d(inner_channel, output_channel, 1, 1, 0)

    def forward(self, x, return_feat=False):
        if x.dim() == 5:
            (b, ch, t, h, w) = x.shape
            # x =
            x = x.permute(0, 2, 1, 3, 4)
            x = x.reshape(1 * 3, 16, 98, 160)
            pixel_unshuffle = nn.PixelUnshuffle(downscale_factor=2)
            x = pixel_unshuffle(x)
            x = x.unsqueeze(0)
            x = x.permute((0, 1, 3, 4, 2))
            x = x.reshape((b, -1, ch * 4))

        b, twh, c = x.shape
        t = twh // (30 * 52)
        x = x.view(-1, 30 * 52, c)
        x = x.permute(0, 2, 1)
        x = x.view(b * t, c, 30, 52)
        x = self.conv1(x)
        hidden = self.conv2(x) + x
        out = self.conv_out(hidden)
        if return_feat:
            feat = hidden.mean(dim=(2, 3))
            return out, feat
        return out


class Discriminator(nn.Module):

    def __init__(
            self,
            stride=8,
            num_h_per_head=1,
            adapter_channel_dims=[1536],
            total_layers=48,
            hidden_dim=1536,
            layer_nums=1,
            feat_channel=1024,
    ):
        super().__init__()
        adapter_channel_dims = adapter_channel_dims * (total_layers // stride)
        self.stride = stride
        self.num_h_per_head = num_h_per_head
        self.head_num = len(adapter_channel_dims)
        self.heads = nn.ModuleList([
            nn.ModuleList([
                DiscriminatorHead(adapter_channel)
                for _ in range(self.num_h_per_head)
            ]) for adapter_channel in adapter_channel_dims
        ])

        self.dino_projs = nn.ModuleList([nn.Linear(feat_channel, 768, bias=False) for _ in range(layer_nums)])
        for id in range(layer_nums):
            nn.init.xavier_uniform_(self.dino_projs[id].weight)

    def forward(self, features, align_layers=None):
        outputs = []
        aligned_feats = []

        assert len(features) == len(self.heads)
        align_set = set() if align_layers is None else set(align_layers)
        for i in range(len(features)):
            for h in self.heads[i]:
                if i in align_set:
                    out, feat = h(features[i], return_feat=True)
                    aligned_feats.append(feat)
                else:
                    out = h(features[i])
                outputs.append(out)

        if align_layers is not None:

            return outputs, aligned_feats
        return outputs
