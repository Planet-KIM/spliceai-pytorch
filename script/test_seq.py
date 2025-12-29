import numpy as np
import torch

def one_hot_encode_sequence(seq):
    """
    단일 DNA 시퀀스를 one-hot encoding하여 (1, 4, sequence_length) 형태의 torch.Tensor로 반환합니다.
    시퀀스의 각 문자에 대해:
      A -> [1, 0, 0, 0]
      C -> [0, 1, 0, 0]
      G -> [0, 0, 1, 0]
      T -> [0, 0, 0, 1]
    (알 수 없는 문자는 모두 0으로 처리)
    """
    # 문자 -> 인덱스 매핑 (대문자로 변환)
    mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    
    seq = seq.upper()
    seq_len = len(seq)
    
    # (sequence_length, 4) 크기의 0으로 채워진 배열 생성
    one_hot = np.zeros((seq_len, 4), dtype=np.float32)
    
    for i, nucleotide in enumerate(seq):
        if nucleotide in mapping:
            one_hot[i, mapping[nucleotide]] = 1.0
        # 알 수 없는 문자는 그대로 0 벡터 처리
    
    # 모델은 (batch, channels, sequence_length) 형태를 기대하므로, transpose 후 batch 차원 추가
    one_hot = one_hot.T  # (4, sequence_length)
    one_hot = np.expand_dims(one_hot, axis=0)  # (1, 4, sequence_length)
    
    return torch.from_numpy(one_hot)

# 사용 예시
if __name__ == '__main__':
    seq = "ACGTACGTNNACGTN"  # 예시 시퀀스 (알 수 없는 문자는 0으로 처리됨)
    one_hot_tensor = one_hot_encode_sequence(seq)
    print("One-hot encoded shape:", one_hot_tensor.shape, one_hot_tensor)
    # 출력 예: torch.Size([1, 4, 15])
