import torch
from spliceai_pytorch.spliceai_pytorch2 import *
import time



# 입력은 (batch, channels, sequence_length) 형태여야 하므로,

cur_time= time.time()
model = SpliceAI2.from_preconfigured('10k_multi')
x = torch.randn([1, 4, 20001])
print(x.shape)
print(x)
probs= model(x)
print(probs)

print(f"time:{time.time()-cur_time}")
