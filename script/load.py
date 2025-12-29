import torch


model = torch.load('torch_gtex15_drop.h5')
x = torch.randn([16, 4, 10000 + 5000])


model.eval()

# 모델 사용 예시
output = model(x)
print(output)
