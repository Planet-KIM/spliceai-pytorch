import torch.nn as nn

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
        nn.Dropout(0.1),
        nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding='same'),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation, padding='same')
    ))

class SpliceAI_80nt(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(4, 32, 1, dilation=1, padding='same')
        self.res_conv1 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block1 = nn.Sequential(
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            nn.Conv1d(32, 32, 1, dilation=1, padding='same')
        )

        self.conv_last = nn.Conv1d(32, 3, 1, dilation=1, padding='same')

    def forward(self, x):
        x = self.conv1(x)
        detour = self.res_conv1(x)
        x = detour + self.block1(x)
        x = self.conv_last(x)

        return rearrange(x[..., 40:5000 + 40], 'b c l -> b l c')

class SpliceAI_400nt(nn.Module):
    S = 400

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(4, 32, 1, dilation=1, padding='same')
        self.res_conv1 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block1 = nn.Sequential(
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
        )

        self.res_conv2 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block2 = nn.Sequential(
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            nn.Conv1d(32, 32, 1, dilation=1, padding='same'),
        )

        self.conv_last = nn.Conv1d(32, 3, 1, dilation=1, padding='same')
    
    def forward(self, x):
        x = self.conv1(x)
        detour = self.res_conv1(x)

        x = self.block1(x)
        detour += self.res_conv2(x)

        x = self.block2(x) + detour
        x = self.conv_last(x)

        return rearrange(x[..., 200:5000 + 200], 'b c l -> b l c')

class SpliceAI_2k(nn.Module):
    S = 2000

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(4, 32, 1, dilation=1, padding='same')
        self.res_conv1 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block1 = nn.Sequential(
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
        )

        self.res_conv2 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block2 = nn.Sequential(
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
        )

        self.res_conv3 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block3 = nn.Sequential(
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            nn.Conv1d(32, 32, 1, dilation=1, padding='same')
        )

        self.conv_last = nn.Conv1d(32, 3, 1, dilation=1, padding='same')

    def forward(self, x):
        x = self.conv1(x)
        detour = self.res_conv1(x)

        x = self.block1(x)
        detour += self.res_conv2(x)

        x = self.block2(x)
        detour += self.res_conv3(x)

        x = self.block3(x) + detour
        x = self.conv_last(x)

        return rearrange(x[..., 1000:5000 + 1000], 'b c l -> b l c')

class SpliceAI_10k(nn.Module):
    S = 10000

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(4, 32, 1, dilation=1, padding='same')
        self.res_conv1 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block1 = nn.Sequential(
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
        )

        self.res_conv2 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block2 = nn.Sequential(
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
        )

        self.res_conv3 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block3 = nn.Sequential(
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
        )

        self.res_conv4 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block4 = nn.Sequential(
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
        )
#
        self.res_conv5 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block5 = nn.Sequential(
            ResidualBlock(32, 32, 41, 50),
            ResidualBlock(32, 32, 41, 50),
            ResidualBlock(32, 32, 41, 50),
            ResidualBlock(32, 32, 41, 50),
        )
#
        self.conv_last = nn.Conv1d(32, 3, 1, dilation=1, padding='same')
    
    def forward(self, x):
        x = self.conv1(x)
        detour = self.res_conv1(x)

        x = self.block1(x)
        detour += self.res_conv2(x)

        x = self.block2(x)
        detour += self.res_conv3(x)

        x = self.block3(x)
        detour += self.res_conv4(x)
#
        x = self.block4(x)
        detour += self.res_conv5(x)
        
        x = self.block5(x) + detour
        x = self.conv_last(x)
#
        #x = self.block4(x) + detour
        #x = self.conv_last(x)
        #return rearrange(x, 'b c l -> b l c')
        return rearrange(x[..., 5000:5000 + 5000], 'b c l -> b l c')


class SpliceAI_re(nn.Module):
    S = 10000

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(4, 32, 1, dilation=1, padding='same')
        self.res_conv1 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block1 = nn.Sequential(
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
        )

        self.res_conv2 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block2 = nn.Sequential(
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
        )

        self.res_conv3 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block3 = nn.Sequential(
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
        )

        self.res_conv4 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block4 = nn.Sequential(
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
        )
#
        self.res_conv5 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block5 = nn.Sequential(
            ResidualBlock(32, 32, 21, 1),
            ResidualBlock(32, 32, 21, 1),
            ResidualBlock(32, 32, 21, 1),
            ResidualBlock(32, 32, 21, 1),
        )
#
        self.conv_last = nn.Conv1d(32, 3, 1, dilation=1, padding='same')
    
    def forward(self, x):
        x = self.conv1(x)
        detour = self.res_conv1(x)

        x = self.block1(x)
        detour += self.res_conv2(x)

        x = self.block2(x)
        detour += self.res_conv3(x)

        x = self.block3(x)
        detour += self.res_conv4(x)
#
        x = self.block4(x)
        detour += self.res_conv5(x)
        
        x = self.block5(x) + detour
        x = self.conv_last(x)
#
        #x = self.block4(x) + detour
        #x = self.conv_last(x)
        #return rearrange(x, 'b c l -> b l c')
        return rearrange(x[..., 5000:5000 + 5000], 'b c l -> b l c')

class SpliceAI_re2(nn.Module):
    S = 10000

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(4, 32, 1, dilation=1, padding='same')
        self.res_conv1 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block1 = nn.Sequential(
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
            ResidualBlock(32, 32, 11, 1),
        )

        self.res_conv2 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block2 = nn.Sequential(
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
            ResidualBlock(32, 32, 11, 4),
        )

        self.res_conv3 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block3 = nn.Sequential(
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
            ResidualBlock(32, 32, 21, 10),
        )

        self.res_conv4 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block4 = nn.Sequential(
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
            ResidualBlock(32, 32, 41, 25),
        )

        self.res_conv5 = nn.Conv1d(32, 32, 1, dilation=1, padding='same')

        self.block5 = nn.Sequential(
            ResidualBlock(32, 32, 9, 1),
            ResidualBlock(32, 32, 9, 1),
            ResidualBlock(32, 32, 9, 1),
            ResidualBlock(32, 32, 9, 1),
        )

        self.lstm = nn.LSTM(input_size=32, hidden_size=64, num_layers=2, batch_first=True, bidirectional=True)
        #self.fc = nn.Linear(64 * 2, 3)
        self.conv_last = nn.Conv1d(128, 3, 1, dilation=1, padding='same')
    
    def forward(self, x):
        x = self.conv1(x)
        detour = self.res_conv1(x)

        x = self.block1(x)
        detour += self.res_conv2(x)

        x = self.block2(x)
        detour += self.res_conv3(x)

        x = self.block3(x)
        detour += self.res_conv4(x)

        x = self.block4(x)
        detour += self.res_conv5(x)
        
        x = self.block5(x) + detour
        x = rearrange(x[..., 5000:5000 + 5000], 'b c l -> b l c')  # LSTM 입력을 위해 형상 변환
        print(x.shape)
        lstm_out, _ = self.lstm(x)
        print(lstm_out.shape)
        #x = self.fc(lstm_out[:, -1, :])  # 마지막 시점의 출력 사용
        x = self.conv_last(lstm_out)
        print(x.shape)
        return x

class SpliceAI():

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
        elif model_name == 're':
            return SpliceAI_re() 
        elif model_name == 're2':
            return SpliceAI_re2() 
        else:
            raise ValueError('Unknown model name: {}'.format(model_name))

if __name__ == '__main__':
    import torch
    x = torch.randn([16, 4, 80 + 5000])
    model = SpliceAI_80nt()
    print(model(x).shape)

    x = torch.randn([16, 4, 400 + 5000])
    model = SpliceAI_400nt()
    print(model(x).shape)

    x = torch.randn([16, 4, 2000 + 5000])
    model = SpliceAI_2k()
    print(model(x).shape)

    x = torch.randn([16, 4, 10000 + 5000])
    model = SpliceAI_10k()
    print(model(x).shape)
    # remake
    x = torch.randn([16, 4, 10000 + 5000])
    model = SpliceAI_re()
    print(model(x).shape)
    # remake
    x = torch.randn([16, 4, 10000 + 5000])
    model = SpliceAI_re2()
    print(model(x).shape)


