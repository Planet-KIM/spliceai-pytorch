import torch
from spliceai_pytorch import SpliceAI
import time

cur_time= time.time()
model_10k = SpliceAI.from_preconfigured('10k')
x = torch.randn([1, 4, 10000 + 300])
print(x.shape)
probs= model_10k(x)
print(probs.shape)

print(f"time:{time.time()-cur_time}")
