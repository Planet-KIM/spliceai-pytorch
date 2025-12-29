import argparse
import os
import sys
import time
import numpy as np
import h5py
import torch
import torch.nn as nn
import wandb
from spliceai_pytorch import SpliceAI


###############################################################################
# 필요시 사용자 환경에 맞게 수정
###############################################################################
CL_max = 10000     # 최대 context length (SpliceAI의 10k 예시)
N_GPUS = 1         # clip_datapoints에서 "N_GPUS" 배수를 맞추는 용도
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
      (i) (CL_max-CL)//2 만큼 양끝을 슬라이싱
      (ii) 남은 샘플 수가 N_GPUS로 나누어떨어지도록 rem 부분 잘라냄
      (iii) Y를 리스트에 감싸서 Keras 구조와 통일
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
    TensorFlow 코드의 print_topl_statistics를 복제:
    - y_true == 1인 위치(idx_true)
    - y_pred argsort -> 상위 k= top_length*len(idx_true)개
    - 교집합 비율
    여기서는 예시로 top_length=1만 사용
    """
    idx_true = np.nonzero(y_true == 1)[0]
    argsorted_y_pred = np.argsort(y_pred)  # 오름차순 인덱스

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
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='2k', required=True,
                        help="모델 종류: 80nt, 400nt, 2k, 10k 등")
    parser.add_argument('--test-h5', required=True,
                        help="테스트 데이터 h5 파일 경로")
    parser.add_argument('--test-model', required=True,
                        help="쉼표(,)로 구분된 모델 PT 파일 경로들, ex) 'm1.pt,m2.pt,m3.pt'")
    parser.add_argument('--batch-size', '-b', type=int, default=18)
    parser.add_argument('--learning-rate', '-lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--use-wandb', action='store_true', default=False)
    args = parser.parse_args()

    if not args.use_wandb:
        os.environ['WANDB_MODE'] = 'disabled'
    wandb.init(project='spliceai-pytorch', config=args, reinit=True)

    seed_everything(args.seed)

    # GPU 환경 가정
    # 명시적으로 cuda:0 사용 (멀티 GPU는 추후 확장)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # 모델 종류별로 CL, input_dim 등 결정 (예시)
    # model에 따라 context length(CL) 설정 예시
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

    # 쉼표로 구분된 여러 모델 경로 파싱 -> 리스트
    #model_paths = [mp.strip() for mp in args.test_model.split(',') if mp.strip()]
    #if len(model_paths) == 0:
    #    print("No model paths provided.")
    #    sys.exit(1)

    # 모델 인스턴스 목록
    models = []
    # 여러 모델 파일(학습 시 랜덤 시드 달랐던)을 순회
    net = SpliceAI.from_preconfigured(args.model)
    test_models = [ os.path.join(args.test_model, path) for path in os.listdir(args.test_model) if '.pth' in path ]
    for mp in test_models:
        # 모델 파라미터 로드
        checkpoint = torch.load(mp, map_location=device)
        net.load_state_dict(checkpoint)
        net.to(device)
        net.eval()
        models.append(net)
    #for mp in model_paths:
    #    net = MyModel(input_dim, hidden_dim, output_dim).to(device)
    #    checkpoint = torch.load(mp, map_location=device)
    #    net.load_state_dict(checkpoint)
    #    net.eval()
    #    models.append(net)
    print(f"[INFO] Loaded {len(models)} models for ensemble.")

    # 테스트 HDF5
    h5f = h5py.File(args.test_h5, 'r')
    # TF 코드: num_idx = len(h5f.keys())//2 (X0, Y0, X1, Y1,...)
    num_idx = len(h5f.keys()) // 2

    start_time = time.time()

    output_class_labels = ['Null', 'Acceptor', 'Donor']

    # Acceptor=1, Donor=2 만 평가
    for output_class in [1, 2]:
        Y_true_global = []
        Y_pred_global = []

        for idx in range(num_idx):
            # (N, seq_len, 4)
            X = h5f[f"X{idx}"][:]
            # (N, seq_len, 3)
            Y = h5f[f"Y{idx}"][:]

            # clip
            Xc, Yc_list = clip_datapoints(X, Y, CL, N_GPUS)
            Yc = Yc_list[0]  # (N', seq_len', 3)

            # shape 변환:
            # 현재 Xc: (N', seq_len', 4) -> Conv1D expects (N', 4, seq_len')
            X_tensor = torch.from_numpy(Xc).float().to(device)
            X_tensor = X_tensor.permute(0, 2, 1)  # (N', 4, seq_len')

            # 앙상블 결과를 담을 넘파이 배열
            # 최종 shape: (N', seq_len', 3) 로 맞춤
            ensemble_pred = np.zeros_like(Yc, dtype=np.float32)

            # 모델별 추론 + 평균
            for net in models:
                with torch.no_grad():
                    # forward -> (N', 3, seq_len')
                    Yp_tensor = net(X_tensor)
                # 모델 출력: (2179, 3, 5000)
                Yp_np = Yp_tensor.cpu().numpy()

                # 만약 batch dimension=1을 추가하고 싶다면:
                # 1) expand dims: (1, 2179, 3, 5000)
                #Yp_np = np.expand_dims(Yp_np, axis=0)
                print(Yp_np.shape)
                # 다시 (N', seq_len', 3)로 permute
                #Yp_np = Yp_tensor.permute(0, 2, 1).cpu().numpy()
                ensemble_pred += (Yp_np / len(models))

            # is_expr 필터
            # (N', seq_len', 3) -> axis=(1,2)에 대해 합이 >=1
            is_expr = (Yc.sum(axis=(1,2)) >= 1)

            # output_class 채널만 flatten
            y_true_flat = Yc[is_expr, :, output_class].flatten()
            y_pred_flat = ensemble_pred[is_expr, :, output_class].flatten()

            Y_true_global.extend(y_true_flat)
            Y_pred_global.extend(y_pred_flat)

        # numpy 변환
        Y_true_global = np.asarray(Y_true_global)
        Y_pred_global = np.asarray(Y_pred_global)

        print(f"\n\033[1m{output_class_labels[output_class]}:\033[0m")
        print_topl_statistics(Y_true_global, Y_pred_global)

    h5f.close()
    print("--- %s seconds ---" % (time.time() - start_time))
    print("--------------------------------------------------------------")

if __name__ == "__main__":
    main()
