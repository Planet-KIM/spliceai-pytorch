import argparse
import os
import sys
import time
import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import wandb
from spliceai_pytorch import SpliceAI

###############################################################################
# (1) 환경에 맞게 수정 가능
###############################################################################
CL_max = 10000  # 최대 context length (SpliceAI의 10k 예시)
N_GPUS = 1      # clip_datapoints에서 "N_GPUS" 배수를 맞추는 용도
###############################################################################

def seed_everything(seed: int = 42):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def clip_datapoints(X, Y, CL, N_GPUS):
    """
    TensorFlow SpliceAI 코드와 동일한 전처리:
      1) (CL_max - CL)//2 만큼 양끝을 슬라이싱
      2) 남은 샘플 수가 N_GPUS 배수가 되도록 슬라이싱
      3) Y를 리스트 형태로 반환(이전 Keras 구조 모방)
    """
    rem = X.shape[0] % N_GPUS
    clip = (CL_max - CL) // 2

    if rem != 0 and clip != 0:
        return X[:-rem, clip:-clip], [Y[:-rem, :, :]]
    elif rem == 0 and clip != 0:
        return X[:, clip:-clip], [Y[:, :, :]]
    elif rem != 0 and clip == 0:
        return X[:-rem], [Y[:-rem, :, :]]
    else:
        return X, [Y]

def print_topl_statistics(y_true, y_pred):
    """
    TensorFlow 코드의 print_topl_statistics 복제:
    - (y_true == 1)인 위치(idx_true)
    - y_pred.argsort() -> 상위 k = top_length * len(idx_true)
    - 교집합 비율
    여기서는 예시로 top_length=1만 사용
    """
    idx_true = np.nonzero(y_true == 1)[0]
    argsorted_y_pred = np.argsort(y_pred)

    topkl_accuracy = []
    for top_length in [1]:
        k = int(top_length * len(idx_true))
        if k == 0:
            topkl_accuracy.append(0.0)
            continue
        idx_pred = argsorted_y_pred[-k:]
        intersect = np.intersect1d(idx_true, idx_pred)
        topkl_acc = float(len(intersect)) / float(min(k, len(idx_true)))
        topkl_accuracy.append(topkl_acc)

    print(("Acc : %.4f\t%d") % (topkl_accuracy[0], len(idx_true)))


###############################################################################
# (2) 데이터셋 / 데이터로더 구현
###############################################################################
class SpliceShardDataset(Dataset):
    """
    하나의 shard(X[idx], Y[idx])에 대한 PyTorch Dataset
    - Xc, Yc: clip_datapoints 후의 array
    - shape: Xc = (N, seq_len, 4), Yc = (N, seq_len, 3)
    - forward 시 (N,4,seq_len)이 되도록 permute 필요 -> DataLoader 내에서 or forward 직전에 처리
    """
    def __init__(self, Xc, Yc):
        super().__init__()
        self.X = Xc
        self.Y = Yc
        self.length = self.X.shape[0]

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # (seq_len, 4), (seq_len, 3)
        # 여기서는 (seq_len, 4), (seq_len, 3) -> 나중에 forward 직전에 permute
        return self.X[idx], self.Y[idx]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='2k', required=True,
                        help="모델 종류: 80nt, 400nt, 2k, 10k 등")
    parser.add_argument('--test-h5', required=True,
                        help="테스트 데이터 h5 파일 경로")
    parser.add_argument('--test-model', required=True,
                        help="모델 폴더 경로(그 안의 .pth 파일들로 앙상블)")
    parser.add_argument('--batch-size', '-b', type=int, default=8)
    parser.add_argument('--learning-rate', '-lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--use-wandb', action='store_true', default=False)
    args = parser.parse_args()

    if not args.use_wandb:
        os.environ['WANDB_MODE'] = 'disabled'
    wandb.init(project='spliceai-pytorch', config=args, reinit=True)

    seed_everything(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # (3) 모델 종류별 context length(CL) 설정
    if args.model == '80nt':
        CL = 80
    elif args.model == '400nt':
        CL = 400
    elif args.model == '2k':
        CL = 2000
    elif args.model == '10k':
        CL = 10000
    elif args.model == '10k_drop':
        CL = 10000
    else:
        print(f"Unknown model type: {args.model}")
        sys.exit(1)

    # (4) 앙상블 모델들 로드
    # test-model 폴더 안의 .pth 파일을 찾아 로드
    test_models = [
        os.path.join(args.test_model, path)
        for path in os.listdir(args.test_model)
        if path.endswith('.pth')
    ]
    if len(test_models) == 0:
        print("No .pth files found in", args.test_model)
        sys.exit(1)

    models = []
    for mp in test_models:
        net = SpliceAI.from_preconfigured(args.model)
        checkpoint = torch.load(mp, map_location=device)
        net.load_state_dict(checkpoint)
        net.to(device)
        net.eval()
        models.append(net)
    print(f"[INFO] Loaded {len(models)} models for ensemble.")

    # (5) HDF5 로드
    h5f = h5py.File(args.test_h5, 'r')
    # 예: num_idx = (X0, Y0, X1, Y1, ...) //2
    num_idx = len(h5f.keys()) // 2

    start_time = time.time()
    output_class_labels = ['Null', 'Acceptor', 'Donor']

    # (6) Acceptor=1, Donor=2 에 대해서만 평가
    for output_class in [1, 2]:
        Y_true_global = []
        Y_pred_global = []

        for idx in range(num_idx):
            # shard별 X, Y 로드
            X = h5f[f"X{idx}"][:]  # (N, seq_len, 4)
            Y = h5f[f"Y{idx}"][:]  # (N, seq_len, 3)

            # clip
            Xc, Yc_list = clip_datapoints(X, Y, CL, N_GPUS)
            Yc = Yc_list[0]  # (N', seq_len', 3)
            Yc = Yc.squeeze(0)
            Nprime, seq_len_prime, _ = Xc.shape
            print(f"Shard {idx} => Xc.shape={Xc.shape}, Yc.shape={Yc.shape}")

            # 만약 Xc.shape[0] < 2라면 skip
            if Xc.shape[0] < 2:
                print(f"Skipping Shard {idx} because only {Xc.shape[0]} samples.")
                continue


            # 앙상블 전체 결과 누적 배열 (CPU 메모리 상)
            # shape = (N', seq_len', 3)
            ensemble_pred = np.zeros_like(Yc, dtype=np.float32)

            # (7) PyTorch Dataset + DataLoader 구성
            ds = SpliceShardDataset(Xc, Yc)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
            #loader = DataLoader(ds, batch_size=args.batch_size,
            #        shuffle=False, drop_last=False)
            # (8) 모델별로 순회하며 추론 -> ensemble_pred 누적
            for net in models:
                # model별 추론 결과 (N', seq_len', 3) -> CPU
                pred_accumulate = np.zeros_like(Yc, dtype=np.float32)

                # 배치 단위로 추론
                start_idx = 0
                for X_batch, _ in loader:
                    bs = X_batch.shape[0]  # 실제 배치 크기
                    # X_batch: (bs, seq_len_prime, 4)
                    X_batch = X_batch.float().to(device)
                    # Conv1D expects (bs,4,seq_len)
                    X_batch = X_batch.permute(0, 2, 1)  # -> (bs, 4, seq_len_prime)

                    with torch.no_grad():
                        Yp_tensor = net(X_batch)  # (bs, 3, seq_len_prime)
                    Yp_np = Yp_tensor.cpu().numpy()  # -> (bs, 3, seq_len_prime)

                    # (bs, seq_len_prime, 3)로 permute
                    #Yp_np = np.transpose(Yp_np, (0, 2, 1))  # (bs, seq_len_prime, 3)

                    # pred_accumulate의 start_idx ~ start_idx+bs 부분에 저장
                    end_idx = start_idx + bs
                    #print(pred_accumulate[start_idx:end_idx].shape, Yp_np.shape)
                    pred_accumulate[start_idx:end_idx] = Yp_np
                    #print(start_idx, end_idx, Yp_np.shape)
                    start_idx += bs

                # 앙상블 누적
                ensemble_pred += (pred_accumulate / len(models))

            # (9) is_expr 필터: (N', seq_len', 3) => axis=(1,2) 합 >= 1
            is_expr = (Yc.sum(axis=(1,2)) >= 1)

            # output_class 채널만 flatten
            y_true_flat = Yc[is_expr, :, output_class].flatten()
            y_pred_flat = ensemble_pred[is_expr, :, output_class].flatten()

            Y_true_global.extend(y_true_flat)
            Y_pred_global.extend(y_pred_flat)

        # (10) 최종 결과 top-l 통계
        Y_true_global = np.asarray(Y_true_global)
        Y_pred_global = np.asarray(Y_pred_global)

        print(f"\n\033[1m{output_class_labels[output_class]}:\033[0m")
        print_topl_statistics(Y_true_global, Y_pred_global)

    h5f.close()
    print("--- %s seconds ---" % (time.time() - start_time))
    print("--------------------------------------------------------------")

if __name__ == "__main__":
    main()
