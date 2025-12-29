import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

#########################
# 모델 정의 (동적 크롭 포함)
#########################


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
    
    def forward(self, x):
        return x + self.fn(x)


def ResidualBlock2(in_channels, out_channels, kernel_size, dilation):
    return Residual(nn.Sequential(
        nn.BatchNorm1d(in_channels),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding='same'),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation, padding='same')
    ))


def ResidualBlock(in_channels, out_channels, kernel_size, dilation):
    return Residual(nn.Sequential(
        nn.BatchNorm1d(in_channels),
        nn.ReLU(),
        nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding='same'),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
        nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation, padding='same')
    ))

#############################################
# 2) Transformer(Attention) 관련 모듈
#############################################
#   - CNN 출력을 (batch, channel, length)에서
#     (length, batch, channel)로 바꿔 Transformer 처리 후 다시 복원

class SelfAttnBlock(nn.Module):
    """
    간단한 TransformerEncoderLayer 하나를 사용하는 Self-Attention 블록 예시.
    d_model=32, nhead=4, feedforward=128 등으로 설정.
    """
    def __init__(self, dim=32, nhead=4, dim_feedforward=128, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False   # (src_len, batch, embed_dim)
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, x):
        # x: (batch, dim, length)
        # 1) (length, batch, dim) 로 변환
        x = rearrange(x, 'b c l -> l b c')
        # 2) Transformer Encoder
        x = self.transformer(x)  # shape 동일 (length, batch, dim)
        # 3) 다시 (batch, dim, length)로
        x = rearrange(x, 'l b c -> b c l')
        return x

#############################################
# 3) Channel Attention (SE Block)
#############################################
#   - 채널마다 가중치(Excitation)를 학습하여 중요한 채널만 강조

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (batch, channels, length)
        b, c, l = x.shape
        y = self.avg_pool(x).view(b, c)           # (b, c)
        y = self.fc(y).view(b, c, 1)             # (b, c, 1)
        return x * y                             # 채널별로 곱

#############################################
# 4) Multi-Scale / Inception 스타일 블록
#############################################
#   - 서로 다른 dilation을 병렬 적용 후 concat

class MultiScaleBlock(nn.Module):
    """
    예시: 4가지 dilation=(1,4,10,25)을 병렬 적용
    out_ch는 크게 잡고, 병렬이 끝난 후 BN+ReLU.
    """
    def __init__(self, in_ch, out_ch, dilations=(1,4,10,25), kernel_size=3):
        super().__init__()
        self.branches = nn.ModuleList([])
        n_branch = len(dilations)
        ch_per_branch = out_ch // n_branch

        for d in dilations:
            conv = nn.Conv1d(
                in_ch, ch_per_branch,
                kernel_size=kernel_size,
                dilation=d,
                padding='same'
            )
            self.branches.append(conv)

        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU()

    def forward(self, x):
        # x: (b, in_ch, length)
        outs = []
        for conv in self.branches:
            outs.append(conv(x))
        x_cat = torch.cat(outs, dim=1)  # (b, out_ch, length)
        x_cat = self.bn(x_cat)
        x_cat = self.act(x_cat)
        return x_cat

# SpliceAI_80nt: 예시 모델 (입력: (batch, 4, 4001) → 출력: (batch, 2001, 3))
class SpliceAI_80nt(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 32, 1, padding='same')
        self.res_conv1 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block1 = nn.Sequential(
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            nn.Conv1d(32, 32, 1, padding='same')
        )
        self.conv_last = nn.Conv1d(32, 3, 1, padding='same')
        
        # 각 ResidualBlock: 1*(11-1)=10 → 총 4블록이면 crop_offset = 40 (좌우 각각 40)
        self.crop_offset = 4 * (11 - 1)
    
    def forward(self, x):
        x = self.conv1(x)
        detour = self.res_conv1(x)
        x = detour + self.block1(x)
        x = self.conv_last(x)
        valid_length = x.shape[-1] - 2 * self.crop_offset
        x = x[..., self.crop_offset : self.crop_offset + valid_length]
        return rearrange(x, 'b c l -> b l c')

# SpliceAI_400nt: (예, crop_offset = 40+160=200)
class SpliceAI_400nt(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 32, 1, padding='same')
        self.res_conv1 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block1 = nn.Sequential(
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1)
        )
        self.res_conv2 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block2 = nn.Sequential(
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            nn.Conv1d(32, 32, 1, padding='same')
        )
        self.conv_last = nn.Conv1d(32, 3, 1, padding='same')
        
        # crop_offset: block1 = 4*10 = 40, block2 = 4*4*(10)=160 → 총 200
        self.crop_offset = 40 + 160
    
    def forward(self, x):
        x = self.conv1(x)
        detour = self.res_conv1(x)
        x = self.block1(x)
        detour = detour + self.res_conv2(x)
        x = self.block2(x) + detour
        x = self.conv_last(x)
        valid_length = x.shape[-1] - 2 * self.crop_offset
        x = x[..., self.crop_offset : self.crop_offset + valid_length]
        return rearrange(x, 'b c l -> b l c')

# SpliceAI_2k: (예, crop_offset = 40 + 160 + 800 = 1000)
class SpliceAI_2k(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 32, 1, padding='same')
        self.res_conv1 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block1 = nn.Sequential(
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1)
        )
        self.res_conv2 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block2 = nn.Sequential(
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4)
        )
        self.res_conv3 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block3 = nn.Sequential(
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            nn.Conv1d(32, 32, 1, padding='same')
        )
        self.conv_last = nn.Conv1d(32, 3, 1, padding='same')
        
        # crop_offset: block1=40, block2=160, block3=800 → 총 1000
        self.crop_offset = 40 + 160 + 800
    
    def forward(self, x):
        x = self.conv1(x)
        detour = self.res_conv1(x)
        x = self.block1(x)
        detour = detour + self.res_conv2(x)
        x = self.block2(x)
        detour = detour + self.res_conv3(x)
        x = self.block3(x) + detour
        x = self.conv_last(x)
        valid_length = x.shape[-1] - 2 * self.crop_offset
        x = x[..., self.crop_offset : self.crop_offset + valid_length]
        return rearrange(x, 'b c l -> b l c')

# SpliceAI_10k: (예, crop_offset = 40+160+800+4000 = 5000)
class SpliceAI_10k(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 32, 1, padding='same')
        self.res_conv1 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block1 = nn.Sequential(
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1)
        )
        self.res_conv2 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block2 = nn.Sequential(
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4)
        )
        self.res_conv3 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block3 = nn.Sequential(
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10)
        )
        self.res_conv4 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block4 = nn.Sequential(
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25)
        )
        self.conv_last = nn.Conv1d(32, 3, 1, padding='same')
        
        # crop_offset: block1=40, block2=160, block3=800, block4=4000 → 총 5000
        self.crop_offset = 40 + 160 + 800 + 4000
    
    def forward(self, x):
        x = self.conv1(x)
        detour = self.res_conv1(x)
        x = self.block1(x)
        detour = detour + self.res_conv2(x)
        x = self.block2(x)
        detour = detour + self.res_conv3(x)
        x = self.block3(x)
        detour = detour + self.res_conv4(x)
        x = self.block4(x) + detour
        x = self.conv_last(x)
        valid_length = x.shape[-1] - 2 * self.crop_offset
        x = x[..., self.crop_offset : self.crop_offset + valid_length]
        return rearrange(x, 'b c l -> b l c')

# SpliceAI_10k: (예, crop_offset = 40+160+800+4000 = 5000)
class SpliceAI_10k_drop(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 32, 1, padding='same')
        self.res_conv1 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block1 = nn.Sequential(
            ResidualBlock2(32, 32, 11, 1),
            ResidualBlock2(32, 32, 11, 1),
            ResidualBlock2(32, 32, 11, 1),
            ResidualBlock2(32, 32, 11, 1)
        )
        self.res_conv2 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block2 = nn.Sequential(
            ResidualBlock2(32, 32, 11, 4),
            ResidualBlock2(32, 32, 11, 4),
            ResidualBlock2(32, 32, 11, 4),
            ResidualBlock2(32, 32, 11, 4)
        )
        self.res_conv3 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block3 = nn.Sequential(
            ResidualBlock2(32, 32, 21, 10),
            ResidualBlock2(32, 32, 21, 10),
            ResidualBlock2(32, 32, 21, 10),
            ResidualBlock2(32, 32, 21, 10)
        )
        self.res_conv4 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block4 = nn.Sequential(
            ResidualBlock2(32, 32, 41, 25),
            ResidualBlock2(32, 32, 41, 25),
            ResidualBlock2(32, 32, 41, 25),
            ResidualBlock2(32, 32, 41, 25)
        )
        self.res_conv5 = nn.Conv1d(32, 32, 1, padding='same')
        
        self.block5 = nn.Sequential(
            ResidualBlock2(32, 32, 11, 4),
            ResidualBlock2(32, 32, 11, 4),
            ResidualBlock2(32, 32, 11, 4),
            ResidualBlock2(32, 32, 11, 4)
        )
        self.conv_last = nn.Conv1d(32, 3, 1, padding='same')
        
        # crop_offset: block1=40, block2=160, block3=800, block4=4000 → 총 5000
        self.crop_offset = 40 + 160 + 800 + 4000
    
    def forward(self, x):
        x = self.conv1(x)
        detour = self.res_conv1(x)
        x = self.block1(x)
        detour = detour + self.res_conv2(x)
        x = self.block2(x)
        detour = detour + self.res_conv3(x)
        x = self.block3(x)
        detour = detour + self.res_conv4(x)
        x = self.block4(x)
        detour = detour + self.res_conv5(x)
        x = self.block5(x) + detour
        x = self.conv_last(x)
        valid_length = x.shape[-1] - 2 * self.crop_offset
        x = x[..., self.crop_offset : self.crop_offset + valid_length]
        return rearrange(x, 'b c l -> b l c')


class SpliceAI_10k_UNet(nn.Module):
    def __init__(self):
        super().__init__()

        # 채널 확장용 처음 Conv
        self.conv_in = nn.Conv1d(4, 32, kernel_size=1, padding='same')

        # Encoder 1단계 (block1 - dilation=1)
        # offset = 4*(11-1)=40
        self.enc1 = nn.Sequential(
            ResidualBlock2(32, 32, 11, 1),
            ResidualBlock2(32, 32, 11, 1),
            ResidualBlock2(32, 32, 11, 1),
            ResidualBlock2(32, 32, 11, 1),
        )

        # Encoder 2단계 (block2 - dilation=4)
        # offset = 4 * 4*(11-1)=160
        self.enc2 = nn.Sequential(
            ResidualBlock2(32, 32, 11, 4),
            ResidualBlock2(32, 32, 11, 4),
            ResidualBlock2(32, 32, 11, 4),
            ResidualBlock2(32, 32, 11, 4),
        )

        # Center (block3 - dilation=10)
        # offset = 4 * 10*(21-1)=800
        self.center = nn.Sequential(
            ResidualBlock2(32, 32, 21, 10),
            ResidualBlock2(32, 32, 21, 10),
            ResidualBlock2(32, 32, 21, 10),
            ResidualBlock2(32, 32, 21, 10),
        )

        # Decoder 2단계 (block4 - dilation=25)
        # offset = 4 * 25*(41-1)=4000
        self.dec2 = nn.Sequential(
            ResidualBlock2(32, 32, 41, 25),
            ResidualBlock2(32, 32, 41, 25),
            ResidualBlock2(32, 32, 41, 25),
            ResidualBlock2(32, 32, 41, 25),
        )

        # 최종 출력 채널: 3
        self.conv_last = nn.Conv1d(32, 3, kernel_size=1, padding='same')

        # crop_offset = 40 + 160 + 800 + 4000 = 5000
        self.crop_offset = 40 + 160 + 800 + 4000

    def forward(self, x):
        """
        x shape: (batch, 4, seq_len)
        최종 출력: (batch, valid_len, 3)
        """
        # 1) 초입부 Conv
        x0 = self.conv_in(x)

        # 2) Encoder 1
        skip1 = self.enc1(x0)

        # 3) Encoder 2
        skip2 = self.enc2(skip1)

        # 4) Center
        c = self.center(skip2)

        # 5) Decoder 2: center + skip2
        d2 = c + skip2
        d2 = self.dec2(d2)

        # 6) 최종: d2 + skip1
        out = d2 + skip1
        out = self.conv_last(out)

        # 7) crop_offset 적용
        valid_length = out.shape[-1] - 2 * self.crop_offset
        out = out[..., self.crop_offset : self.crop_offset + valid_length]

        # 8) 채널 차원 → 마지막 차원으로 (batch, length, channel)
        out = rearrange(out, 'b c l -> b l c')
        return out

class SpliceAI_10k_Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        # 1) 입력 채널 확장
        self.conv1 = nn.Conv1d(4, 32, 1, padding='same')
        self.res_conv1 = nn.Conv1d(32, 32, 1, padding='same')

        # 2) block1 (dilation=1)
        self.block1 = nn.Sequential(
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1)
        )
        self.res_conv2 = nn.Conv1d(32, 32, 1, padding='same')

        # 3) block2 (dilation=4)
        self.block2 = nn.Sequential(
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4)
        )
        self.res_conv3 = nn.Conv1d(32, 32, 1, padding='same')

        # 4) block3 (dilation=10)
        self.block3 = nn.Sequential(
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10)
        )

        # 4-1) Transformer Self-Attention (추가!)
        self.self_attn_block3 = SelfAttnBlock(
            dim=32, nhead=4, dim_feedforward=128, dropout=0.1
        )

        self.res_conv4 = nn.Conv1d(32, 32, 1, padding='same')

        # 5) block4 (dilation=25)
        self.block4 = nn.Sequential(
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25)
        )
        self.conv_last = nn.Conv1d(32, 3, 1, padding='same')

        # crop_offset = 5000 (동일)
        self.crop_offset = 40 + 160 + 800 + 4000

    def forward(self, x):
        """
        x: (batch, 4, seq_len)
        return: (batch, valid_len, 3)
        """
        # 초입
        x = self.conv1(x)
        detour = self.res_conv1(x)

        # block1
        x = self.block1(x)
        detour = detour + self.res_conv2(x)

        # block2
        x = self.block2(x)
        detour = detour + self.res_conv3(x)

        # block3
        x = self.block3(x)
        # 추가: Self-Attention
        x = self.self_attn_block3(x)

        detour = detour + self.res_conv4(x)

        # block4
        x = self.block4(x) + detour

        # 마지막 Conv
        x = self.conv_last(x)

        # crop_offset
        valid_length = x.shape[-1] - 2 * self.crop_offset
        x = x[..., self.crop_offset : self.crop_offset + valid_length]

        # (batch, c, length) -> (batch, length, c)
        x = rearrange(x, 'b c l -> b l c')
        return x

class SpliceAI_10k_Transformer_SE(nn.Module):
    def __init__(self):
        super().__init__()
        # 동일 구조
        self.conv1 = nn.Conv1d(4, 32, 1, padding='same')
        self.res_conv1 = nn.Conv1d(32, 32, 1, padding='same')

        self.block1 = nn.Sequential(
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1)
        )
        self.se1 = SEBlock(32, reduction=16)
        self.res_conv2 = nn.Conv1d(32, 32, 1, padding='same')

        self.block2 = nn.Sequential(
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4)
        )
        self.se2 = SEBlock(32, reduction=16)
        self.res_conv3 = nn.Conv1d(32, 32, 1, padding='same')

        self.block3 = nn.Sequential(
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10)
        )
        self.self_attn_block3 = SelfAttnBlock(32, 4, 128, 0.1)
        self.se3 = SEBlock(32, reduction=16)
        self.res_conv4 = nn.Conv1d(32, 32, 1, padding='same')

        self.block4 = nn.Sequential(
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25)
        )
        self.se4 = SEBlock(32, reduction=16)

        self.conv_last = nn.Conv1d(32, 3, 1, padding='same')

        # crop_offset = 5000
        self.crop_offset = 40 + 160 + 800 + 4000

    def forward(self, x):
        x = self.conv1(x)
        detour = self.res_conv1(x)

        # block1 + SE
        x = self.block1(x)
        x = self.se1(x)
        detour = detour + self.res_conv2(x)

        # block2 + SE
        x = self.block2(x)
        x = self.se2(x)
        detour = detour + self.res_conv3(x)

        # block3 + Self-Attn + SE
        x = self.block3(x)
        x = self.self_attn_block3(x)
        x = self.se3(x)
        detour = detour + self.res_conv4(x)

        # block4 + SE
        x = self.block4(x) + detour
        x = self.se4(x)

        # 마지막 Conv
        x = self.conv_last(x)

        # crop_offset
        valid_length = x.shape[-1] - 2 * self.crop_offset
        x = x[..., self.crop_offset : self.crop_offset + valid_length]
        return rearrange(x, 'b c l -> b l c')

# Factory 함수
class SpliceAI:
    @staticmethod
    def from_preconfigured(model_name):
        if model_name == '80nt':
            return SpliceAI_80nt()
        elif model_name == '400nt':
            return SpliceAI_400nt()
        elif model_name == '2k':
            return SpliceAI_2k()
        elif model_name == '10k':
            return SpliceAI_10k()
        elif model_name == '10k_drop':
            return SpliceAI_10k_drop()
        elif model_name == '10k_unet':
            return SpliceAI_10k_UNet()
        elif model_name == '10k_multi':
            return SpliceAI_10k_Transformer_SE()
            #return SpliceAI_10k_Transformer_SE_Inception()
        elif model_name == '10k_trans':
            return SpliceAI_10k_Transformer()
        else:
            raise ValueError('Unknown model name: {}'.format(model_name))




