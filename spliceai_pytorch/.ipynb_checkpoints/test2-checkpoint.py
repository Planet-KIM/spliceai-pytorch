import argparse
import tqdm
import random
import h5py
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader
from spliceai_pytorch import SpliceAI
from sklearn.metrics import average_precision_score

import wandb
import os
import numpy as np


os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"]= "0"


#########################
# 2. One-Hot 인코딩 함수
#########################

def one_hot_encode_sequence(seq):
    """
    DNA 시퀀스를 one-hot 인코딩하여 (1, 4, sequence_length) 형태의 torch.Tensor를 반환합니다.
    A -> [1, 0, 0, 0]
    C -> [0, 1, 0, 0]
    G -> [0, 0, 1, 0]
    T -> [0, 0, 0, 1]
    알 수 없는 문자는 모두 0 벡터로 처리합니다.
    """
    mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    seq = seq.upper()
    seq_len = len(seq)
    one_hot = np.zeros((seq_len, 4), dtype=np.float32)
    for i, nucleotide in enumerate(seq):
        if nucleotide in mapping:
            one_hot[i, mapping[nucleotide]] = 1.0
    one_hot = one_hot.T  # (4, sequence_length)
    one_hot = np.expand_dims(one_hot, axis=0)  # (1, 4, sequence_length)
    return torch.from_numpy(one_hot)


def validate(model, h5f, val_shard_idxs, batch_size, criterion):
    model.eval()
    out_list, label_list = [], []
    for shard_idx in val_shard_idxs:
        X = h5f[f'X{shard_idx}'][:].transpose(0, 2, 1)
        Y = h5f[f'Y{shard_idx}'][0, ...]
        ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(Y).float())
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)
        bar = tqdm.tqdm(loader, leave=False, total=len(loader))
        for batch in bar:
            X_batch, Y_batch = batch[0].cuda(), batch[1].cuda()
            _out = model(X_batch).detach().cpu()
            _label = Y_batch.detach().cpu()
            out_list.append(_out)
            label_list.append(_label)
    out_cat = torch.cat(out_list, dim=0)
    label_cat = torch.cat(label_list, dim=0)
    out_prob = out_cat.softmax(dim=-1)
    loss = criterion(out_cat.reshape(-1, 3), label_cat.argmax(dim=-1).view(-1))
    top_k_acc_1 = top_k_accuracy(out_prob[:, :, 1], label_cat[:, :, 1])
    top_k_acc_2 = top_k_accuracy(out_prob[:, :, 2], label_cat[:, :, 2])
    auprc_1 = average_precision_score(label_cat[:, :, 1].view(-1).numpy(),
                                      out_prob[:, :, 1].view(-1).numpy())
    auprc_2 = average_precision_score(label_cat[:, :, 2].view(-1).numpy(),
                                      out_prob[:, :, 2].view(-1).numpy())
    print(f'Val loss: {loss.item():.4f}, topk_acc: {top_k_acc_1.item():.4f}, topk_don: {top_k_acc_2.item():.4f}, auprc_acc: {auprc_1:.4f}, auprc_don: {auprc_2:.4f}')
    wandb.log({
        'val/loss': loss.item(),
        'val/topk_acceptor': top_k_acc_1.item(),
        'val/topk_donor': top_k_acc_2.item(),
        'val/auprc_acceptor': auprc_1,
        'val/auprc_donor': auprc_2,
    })
    return loss.item()
import torch
from torch.utils.data import DataLoader, TensorDataset
import tqdm

def top_k_accuracy(pred_probs, labels):
    """
    pred_probs, labels: (N, T) 또는 1D (N,) 등 자유롭게 들어올 수 있음.
    내부에서 .view(-1)로 1D로 펼친 뒤,
    (labels==1.0).sum() 개수(k)만큼 pred_probs에서 topk를 뽑아 정답 비율 계산.
    """
    pred_probs, labels = map(lambda x: x.view(-1), [pred_probs, labels])
    k = (labels == 1.0).sum().item()
    if k == 0:
        return torch.tensor(0.0, device=pred_probs.device)
    _, top_k_indices = pred_probs.topk(k)
    correct = labels[top_k_indices] == 1.0
    return correct.float().mean()

def test(model, h5f, test_shard_idxs, batch_size, criterion, test_models):
    # GPU를 명시적으로 사용
    device = torch.device("cuda:0")  # 또는 "cuda"도 가능
    model.to(device)
    
    # 앙상블용: 여러 모델의 out_prob(확률)를 쌓을 리스트
    ensemble_out_prob_list = []
    # 라벨(ground truth)은 모든 모델에서 동일하므로 한 번만 확보
    label_cat_global = None
    
    # 여러 모델 파일(학습 시 랜덤 시드 달랐던)을 순회
    for test_model_path in test_models:
        # 모델 파라미터 로드
        checkpoint = torch.load(test_model_path, map_location=device)
        model.load_state_dict(checkpoint)
        model.eval()
        
        out_list, label_list = [], []
        
        # test_shard_idxs를 순회하며 데이터셋 읽고 추론
        for shard_idx in test_shard_idxs:
            X = h5f[f'X{shard_idx}'][:].transpose(0, 2, 1)  # 예: (N, Feature, T) -> (N, T, Feature)
            Y = h5f[f'Y{shard_idx}'][0, ...]               # 실제 shape 확인 필요: (N, T, 3) 등
            
            ds = TensorDataset(torch.from_numpy(X).float(),
                               torch.from_numpy(Y).float())
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                                num_workers=8, pin_memory=True)
            
            bar = tqdm.tqdm(loader, leave=False, total=len(loader))
            for X_batch, Y_batch in bar:
                # GPU로 이동
                X_batch = X_batch.to(device)
                Y_batch = Y_batch.to(device)
                
                with torch.no_grad():
                    _out = model(X_batch)   # 예측 로짓/logits. shape 예: (batch, T, 3)
                
                out_list.append(_out.detach().cpu())
                label_list.append(Y_batch.detach().cpu())
        
        # 한 모델에 대한 모든 배치를 이어붙임
        # 예: out_cat -> (전체 테스트 샘플 수, T, 3)
        out_cat = torch.cat(out_list, dim=0)
        label_cat = torch.cat(label_list, dim=0)

        # 분류 문제 -> 소프트맥스 계산 (out_cat: (N, T, 3))
        out_prob = torch.softmax(out_cat, dim=-1)  # (N, T, 3)
        
        # 앙상블 리스트에 추가
        ensemble_out_prob_list.append(out_prob)
        
        # label은 모든 모델에 동일하므로, 첫 번째 모델에서만 저장
        if label_cat_global is None:
            label_cat_global = label_cat
        else:
            # 혹시 라벨이 다를 경우 에러
            assert label_cat_global.shape == label_cat.shape, \
                "Labels differ among models/shards!"
    
    # -------------------------------------
    # 앙상블 평균: [num_models, N, T, 3] -> mean -> (N, T, 3)
    ensemble_out_probs = torch.stack(ensemble_out_prob_list, dim=0)  # (num_models, N, T, 3)
    mean_out_prob = ensemble_out_probs.mean(dim=0)                   # (N, T, 3)

    # 최종 라벨
    label_cat = label_cat_global  # (N, T, 3)

    # -------------------------------------
    # 손실(loss) 계산 (CrossEntropy 가정)
    # 라벨이 원핫(One-hot)이면 argmax로 인덱스 얻기
    # mean_out_prob: (N, T, 3) -> (N*T, 3)
    # 라벨: (N, T, 3) -> argmax -> (N, T) -> (N*T,)
    mean_out_prob_flat = mean_out_prob.view(-1, 3)
    label_cat_idx = label_cat.argmax(dim=-1).view(-1)
    print("idx: ", len(label_cat_idx), mean_out_prob.shape)
    
    # GPU 상에서 loss 계산해야 한다면 텐서를 옮김
    # (평가 시점이라 CPU로만 계산해도 되지만, GPU에서 계산이 빠를 수도 있음)
    mean_out_prob_flat = mean_out_prob_flat.to(device)
    label_cat_idx = label_cat_idx.to(device)
    
    loss = criterion(mean_out_prob_flat, label_cat_idx)

    # -------------------------------------
    # 정확도(top_k_accuracy) & AUPRC 계산
    # mean_out_prob, label_cat는 (N, T, 3)라고 가정
    # acceptor=1, donor=2 인덱스를 각각 top_k_accuracy로 계산
    # top_k_accuracy 내부에서 .view(-1) 적용
    acceptor_prob = mean_out_prob[:, :, 1]
    acceptor_label = label_cat[:, :, 1]
    
    donor_prob = mean_out_prob[:, :, 2]
    donor_label = label_cat[:, :, 2]
    
    top_k_acc_1 = top_k_accuracy(acceptor_prob, acceptor_label)
    top_k_acc_2 = top_k_accuracy(donor_prob, donor_label)

    from sklearn.metrics import average_precision_score
    auprc_1 = average_precision_score(
        acceptor_label.view(-1).numpy(),
        acceptor_prob.view(-1).numpy()
    )
    auprc_2 = average_precision_score(
        donor_label.view(-1).numpy(),
        donor_prob.view(-1).numpy()
    )

    print(f"Test loss: {loss.item():.4f}, "
          f"topk_acc: {top_k_acc_1.item():.4f}, topk_don: {top_k_acc_2.item():.4f}, "
          f"auprc_acc: {auprc_1:.4f}, auprc_don: {auprc_2:.4f}")
    
    # wandb.log({
    #     'test/loss': loss.item(),
    #     'test/topk_acceptor': top_k_acc_1.item(),
    #     'test/topk_donor': top_k_acc_2.item(),
    #     'test/auprc_acceptor': auprc_1,
    #     'test/auprc_donor': auprc_2,
    # })

    return loss.item(), top_k_acc_1.item(), top_k_acc_2.item()
#########################
# 4. Seed 설정 함수
#########################

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    # 아래 옵션은 재현성을 위해 사용할 수 있습니다.
    # torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.deterministic = True

#########################
# 5. Main 함수
#########################

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='2k', required=True, help="모델 종류: 80nt, 400nt, 2k, 10k 10k_drop, 10k_unet, 10k_multi")
    parser.add_argument('--test-h5', required=True, help="테스트 데이터 h5 파일 경로")
    parser.add_argument('--test-model', required=True, help="테스트 model pt 파일 경로")
    parser.add_argument('--batch-size', '-b', type=int, default=18)
    parser.add_argument('--learning-rate', '-lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--use-wandb', action='store_true', default=False)
    args = parser.parse_args()
    print(args.test_model)
    if not args.use_wandb:
        os.environ['WANDB_MODE'] = 'disabled'
    wandb.init(project='spliceai-pytorch', config=args, reinit=True)
    seed_everything(args.seed)
     
    test_h5f = h5py.File(args.test_h5, 'r')
    
    #num_shards = len(train_h5f.keys()) // 2
    #shard_idxs = np.random.permutation(num_shards)
    #train_shard_idxs = shard_idxs[:int(0.9 * num_shards)]
    #val_shard_idxs = shard_idxs[int(0.9 * num_shards):]
    test_shard_idxs = np.arange(len(test_h5f.keys()) // 2)
    
    model = SpliceAI.from_preconfigured(args.model)
    test_models = [ os.path.join(args.test_model, path) for path in os.listdir(args.test_model) if '.pth' in path ]
    acceptor_array, donor_array = [], []
    #for test_model in test_models:
        #print('Taget_model: ', test_model)
        #checkpoint = torch.load(test_model)
        #model.load_state_dict(checkpoint)

        #model.cuda()
        
    criterion = torch.nn.CrossEntropyLoss()
    #optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    #scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[12,13,14,15], gamma=0.5)
    
    start_time = time.time()

    best_val_loss = float('inf')  # 최적 검증 손실 초기값 설정

    #val_loss = validate(model, train_h5f, val_shard_idxs, args.batch_size, criterion)
    test_loss, acceptor_topk, donor_topk = test(model, test_h5f, test_shard_idxs, args.batch_size, criterion, test_models)
    #acceptor_array.append(acceptor_topk)
    #donor_array.append(donor_topk)

    #print(f"Acceptor: {sum(acceptor_array) / len(acceptor_array)} | Donor: {sum(donor_array) / len(donor_array)}")
    print("Epoch time: {:.2f} seconds".format(time.time() - start_time))
    #train_h5f.close()
    test_h5f.close()

if __name__ == '__main__':
    main()
