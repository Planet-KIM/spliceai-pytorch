import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return x + self.fn(x)

def ResidualBlock(in_channels, out_channels, kernel_size, dilation):
    return Residual(nn.Sequential(
        nn.BatchNorm1d(in_channels),
        nn.ReLU(),
        nn.Conv1d(in_channels, out_channels, kernel_size,
                  dilation=dilation, padding='same'),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
        nn.Conv1d(out_channels, out_channels, kernel_size,
                  dilation=dilation, padding='same')
    ))

def ResidualBlock2(in_channels, out_channels, kernel_size, dilation):
    """ Dropout이 포함된 버전 """
    return Residual(nn.Sequential(
        nn.BatchNorm1d(in_channels),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Conv1d(in_channels, out_channels, kernel_size,
                  dilation=dilation, padding='same'),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Conv1d(out_channels, out_channels, kernel_size,
                  dilation=dilation, padding='same')
    ))

class SpliceAI_80nt_UNet(nn.Module):
    def __init__(self):
        super().__init__()

        # 1) 첫 Conv로 channel 확장
        self.conv_in = nn.Conv1d(4, 32, kernel_size=1, padding='same')

        # 2) Encoder 1단계 (enc1)
        self.enc1 = nn.Sequential(
            ResidualBlock(32, 32, kernel_size=11, dilation=1),
            ResidualBlock(32, 32, kernel_size=11, dilation=1),
        )

        # 3) Encoder 2단계 (enc2)
        self.enc2 = nn.Sequential(
            ResidualBlock(32, 32, kernel_size=11, dilation=1),
            ResidualBlock(32, 32, kernel_size=11, dilation=1),
        )

        # 4) Center (bottleneck)
        self.center = nn.Sequential(
            ResidualBlock(32, 32, kernel_size=11, dilation=1),
            ResidualBlock(32, 32, kernel_size=11, dilation=1),
        )

        # 5) Decoder 2단계 (dec2)
        #    skip2(=enc2 출력) + center 출력 → dec2
        self.dec2 = nn.Sequential(
            ResidualBlock(32, 32, kernel_size=11, dilation=1),
            ResidualBlock(32, 32, kernel_size=11, dilation=1),
        )

        # 6) Decoder 1단계 (dec1)
        #    skip1(=enc1 출력) + dec2 출력 → dec1
        self.dec1 = nn.Sequential(
            ResidualBlock(32, 32, kernel_size=11, dilation=1),
            ResidualBlock(32, 32, kernel_size=11, dilation=1),
        )

        # 7) 마지막 Conv
        self.conv_last = nn.Conv1d(32, 3, kernel_size=1, padding='same')

        # 기존 SpliceAI_80nt의 crop_offset 유지
        # block마다 kernel=11, dilation=1 → (11 - 1) = 10
        # block이 4개(혹은 그 이상)면 총 4 * 10 = 40 → 여기서는 실제 반복 횟수에 맞춰 조정 가능
        self.crop_offset = 4 * (11 - 1)

    def forward(self, x):
        # x.shape = (batch, 4, 4001) 라고 가정

        # 1) 초입부 conv
        x0 = self.conv_in(x)

        # 2) Encoder 1단계
        skip1 = self.enc1(x0)  # (batch, 32, length) 유지

        # 3) Encoder 2단계
        skip2 = self.enc2(skip1)

        # 4) Center
        c = self.center(skip2)

        # 5) Decoder 2단계: skip2 + c
        d2 = c + skip2  # 단순히 Residual처럼 더하거나, torch.cat으로 concat 후 Conv 처리도 가능
        d2 = self.dec2(d2)

        # 6) Decoder 1단계: skip1 + d2
        d1 = d2 + skip1
        d1 = self.dec1(d1)

        # 7) 마지막 Conv
        out = self.conv_last(d1)

        # 8) crop_offset 처리
        valid_length = out.shape[-1] - 2 * self.crop_offset
        out = out[..., self.crop_offset : self.crop_offset + valid_length]

        # 9) (batch, C, L) → (batch, L, C)
        out = rearrange(out, 'b c l -> b l c')
        return out


# Factory 함수
class SpliceAI2:
    @staticmethod
    def from_preconfigured(model_name):
        if model_name == '80nt':
            return SpliceAI_80nt_UNet()
        else:
            raise ValueError('Unknown model name: {}'.format(model_name))
