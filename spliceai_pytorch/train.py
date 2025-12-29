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

#########################
# 3. 평가 지표 및 학습/검증/테스트 루프
#########################

def top_k_accuracy(pred_probs, labels):
    pred_probs, labels = map(lambda x: x.view(-1), [pred_probs, labels])
    k = (labels == 1.0).sum().item()
    if k == 0:
        return torch.tensor(0.0)
    _, top_k_indices = pred_probs.topk(k)
    correct = labels[top_k_indices] == 1.0
    return correct.float().mean()

def train(model, h5f, train_shard_idxs, batch_size, optimizer, criterion):
    model.train()
    running_output, running_label = [], []
    batch_idx = 0
    # 샤드 순서를 랜덤하게 섞어서 반복
    for i, shard_idx in enumerate(np.random.permutation(train_shard_idxs), 1):
        # HDF5에서 데이터 읽기: X는 (batch, seq_length, 4) → transpose 후 (batch, 4, seq_length)
        X = h5f[f'X{shard_idx}'][:].transpose(0, 2, 1)
        Y = h5f[f'Y{shard_idx}'][0, ...]
        ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(Y).float())
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=8, pin_memory=True)
        bar = tqdm.tqdm(loader, leave=False, total=len(loader), desc=f'Shard {i}/{len(train_shard_idxs)}')
        for batch in bar:
            X_batch, Y_batch = batch[0].cuda(), batch[1].cuda()
            optimizer.zero_grad()
            out = model(X_batch)  # 출력: (batch, valid_length, 3)
            loss = criterion(out.reshape(-1, 3), Y_batch.argmax(dim=-1).view(-1))
            loss.backward()
            optimizer.step()
            
            running_output.append(out.detach().cpu())
            running_label.append(Y_batch.detach().cpu())
            
            if batch_idx % 1000 == 0:
                running_output_cat = torch.cat(running_output, dim=0)
                running_label_cat = torch.cat(running_label, dim=0)
                running_output_prob = running_output_cat.softmax(dim=-1)
                top_k_acc_1 = top_k_accuracy(running_output_prob[:, :, 1], running_label_cat[:, :, 1])
                top_k_acc_2 = top_k_accuracy(running_output_prob[:, :, 2], running_label_cat[:, :, 2])
                auprc_1 = average_precision_score(running_label_cat[:, :, 1].view(-1).numpy(),
                                                  running_output_prob[:, :, 1].view(-1).numpy())
                auprc_2 = average_precision_score(running_label_cat[:, :, 2].view(-1).numpy(),
                                                  running_output_prob[:, :, 2].view(-1).numpy())
                bar.set_postfix(loss=f'{loss.item():.4f}', 
                                topk_acc=f'{top_k_acc_1.item():.4f}', 
                                topk_don=f'{top_k_acc_2.item():.4f}', 
                                auprc_acc=f'{auprc_1:.4f}', 
                                auprc_don=f'{auprc_2:.4f}')
                running_output, running_label = [], []
                wandb.log({
                    'train/loss': loss.item(),
                    'train/topk_acceptor': top_k_acc_1.item(),
                    'train/topk_donor': top_k_acc_2.item(),
                    'train/auprc_acceptor': auprc_1,
                    'train/auprc_donor': auprc_2,
                })
            batch_idx += 1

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

def test(model, h5f, test_shard_idxs, batch_size, criterion):
    model.eval()
    out_list, label_list = [], []
    for shard_idx in test_shard_idxs:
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
    print(f'Test loss: {loss.item():.4f}, topk_acc: {top_k_acc_1.item():.4f}, topk_don: {top_k_acc_2.item():.4f}, auprc_acc: {auprc_1:.4f}, auprc_don: {auprc_2:.4f}')
    wandb.log({
        'test/loss': loss.item(),
        'test/topk_acceptor': top_k_acc_1.item(),
        'test/topk_donor': top_k_acc_2.item(),
        'test/auprc_acceptor': auprc_1,
        'test/auprc_donor': auprc_2,
    })
    return loss.item()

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
    parser.add_argument('--output', required=True, help="저장할 모델 파일 경로")
    parser.add_argument('--train-h5', required=True, help="학습 데이터 h5 파일 경로")
    parser.add_argument('--test-h5', required=True, help="테스트 데이터 h5 파일 경로")
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', '-b', type=int, default=18)
    parser.add_argument('--learning-rate', '-lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--use-wandb', action='store_true', default=False)
    args = parser.parse_args()
    
    if not args.use_wandb:
        os.environ['WANDB_MODE'] = 'disabled'
    wandb.init(project='spliceai-pytorch', config=args, reinit=True)
    seed_everything(args.seed)
    
    train_h5f = h5py.File(args.train_h5, 'r')
    test_h5f = h5py.File(args.test_h5, 'r')
    
    num_shards = len(train_h5f.keys()) // 2
    shard_idxs = np.random.permutation(num_shards)
    train_shard_idxs = shard_idxs[:int(0.9 * num_shards)]
    val_shard_idxs = shard_idxs[int(0.9 * num_shards):]
    test_shard_idxs = np.arange(len(test_h5f.keys()) // 2)
    
    model = SpliceAI.from_preconfigured(args.model)
    model.cuda()
    
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[12,13,14,15], gamma=0.5)
    
    start_time = time.time()
    """
    for epoch in range(args.epochs):
        print(f"Epoch {epoch+1}/{args.epochs}")
        train(model, train_h5f, train_shard_idxs, args.batch_size, optimizer, criterion)
        validate(model, train_h5f, val_shard_idxs, args.batch_size, criterion)
        test(model, test_h5f, test_shard_idxs, args.batch_size, criterion)
        scheduler.step()
        print("Epoch time: {:.2f} seconds".format(time.time() - start_time))
        start_time = time.time()
    
    torch.save(model.state_dict(), args.output)
    train_h5f.close()
    test_h5f.close()
    """
    best_val_loss = float('inf')  # 최적 검증 손실 초기값 설정

    for epoch in range(args.epochs):
        print(f"Epoch {epoch+1}/{args.epochs}")
        train(model, train_h5f, train_shard_idxs, args.batch_size, optimizer, criterion)
        val_loss = validate(model, train_h5f, val_shard_idxs, args.batch_size, criterion)
        test_loss = test(model, test_h5f, test_shard_idxs, args.batch_size, criterion)

        # 스케줄러 업데이트
        scheduler.step()

        # 검증 손실이 가장 낮으면 모델을 저장 (체크포인트)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), args.output)
            print(f"Best model updated at epoch {epoch+1} with val_loss: {val_loss:.4f}")

        print("Epoch time: {:.2f} seconds".format(time.time() - start_time))
        start_time = time.time()
    train_h5f.close()
    test_h5f.close()

if __name__ == '__main__':
    main()
