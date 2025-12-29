import torch
import random
from spliceai_pytorch import SpliceAI


import numpy as np


def generate_random_sequence(length, alphabet='ATCG'):
    return ''.join(random.choices(alphabet, k=length))


def one_hot_encode(seq):

    map = np.asarray([[0, 0, 0, 0],
                      [1, 0, 0, 0],
                      [0, 1, 0, 0],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]])

    seq = seq.upper().replace('A', '\x01').replace('C', '\x02')
    seq = seq.replace('G', '\x03').replace('T', '\x04').replace('N', '\x00')

    return map[np.fromstring(seq, np.int8) % 5]

model_80nt = SpliceAI.from_preconfigured('80nt')
# model_400nt = SpliceAI.from_preconfigured('400nt')
# model_2k = SpliceAI.from_preconfigured('2k')
model_10k = SpliceAI.from_preconfigured('10k')
model_weights_path = './torch_gtex15_drop.h5'
model_10k.load_state_dict(torch.load(model_weights_path))
model_10k.eval()

# ... training ...
#x = torch.randn([2, 4, 80 + 5000])  # Predicts Donor/Acceptor probs only for core 5000nt region.
#print(x, x.shape)

with open('./seq.txt', 'r') as f:
    lines = f.readlines()
input_sequence = lines[0].replace("\n", '').upper()
print(len(input_sequence))

x= torch.from_numpy(one_hot_encode(input_sequence)[None, :]).float()

#input_sequence = 'CGATCTGACGTGGGTGTCATCGCATTATCGATATTGCAT'
#sequence_length = 10000
#x = torch.from_numpy(one_hot_encode('N'*(sequence_length//2) + input_sequence + 'N'*(sequence_length//2))[None, :]).float()
print(x, x.shape)
x = x.permute(0, 2, 1)
probs = model_10k(x)  # (1, 5000, 3)
print(probs, probs.shape)
#print(probs[0][9999:])
#out = torch.cat(probs, dim=0)
out_prob = probs.softmax(dim=-1)
result_prob = out_prob[0][5000:5000+10000+1]
print(result_prob[2620:5000])
print(result_prob.shape)
#print(out_prob[0][5000:5000+len(input_sequence)])
#print(out_prob[0][5000:5000+len(input_sequence)].shape)
"""
sequence = generate_random_sequence(sequence_length)
x = torch.from_numpy(one_hot_encode(sequence)[None, :]).float()
x = x.permute(0, 2, 1)
#x = torch.from_numpy(one_hot_encode(sequence)).float()
print(x, x.shape)

#probs = model_80nt(x)  # (1, 5000, 3)
probs = model_10k(x)  # (1, 5000, 3)
print(probs, probs.shape)"""


