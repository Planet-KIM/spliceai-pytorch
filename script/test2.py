import torch
from spliceai_pytorch import *
import time



# 입력은 (batch, channels, sequence_length) 형태여야 하므로,

cur_time= time.time()
model = SpliceAI.from_preconfigured('10k_multi')
x = torch.randn([1, 4, 10001])
print(x.shape)
print(x)
probs= model(x)
print(probs)
model = SpliceAI.from_preconfigured('10k')
print(x.shape)
print(x)
probs= model(x)
print(probs)
print(f"time:{time.time()-cur_time}")
