import torch
from spliceai_pytorch import SpliceAI  # 또는 모델 정의가 있는 파일에서 import
import torch.nn.functional as F
from jklib.genome import locus
import numpy as np
import traceback
import os
import pandas as pd

def one_hot_encode_sequence_torch(seq):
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

def replace_dna_ref_to_alt(chrom,pos,ref,alt,start_index,end_index,strand,context,model,assembly='hg38'):
    dna_sequence=locus(f"{chrom}:{str(start_index)}-{str(end_index)}{strand}")
    dna_sequence=dna_sequence.twoBitFrag2(assemlby).upper()

    if dna_sequence[pos-start_index:pos-start_index+len(ref)]!=ref:
        print('Error in positioning')

    original_dna_sequence=dna_sequence
    altered_dna_sequence=dna_sequence[:pos-start_index] + alt + dna_sequence[pos-start_index+len(ref):]

    return original_dna_sequence,altered_dna_sequence


def replace_dna_ref_to_alt2(dna_sequence,pos,ref,alt,max_distance):
    original_dna_sequence=dna_sequence
    altered_dna_sequence=dna_sequence[:5000+max_distance] + alt + dna_sequence[5000+max_distance+len(ref):]
    return original_dna_sequence,altered_dna_sequence



def predicted_values(sequence, strand, max_distance, allele):
    """
    Parameters
    ----------
    sequence: str
        DNA sequence
    strand: str
        '-' or '+'
    model: str
        splice model
    allele: str
        'ref' or 'alt'

    Returns
    -------
    predicted_value:
    predicted_value_for_common:
    predicted_value_for_raw:
    acceptor_prob:
    donor_prob:

    """
    encoded_dna_sequence = one_hot_encode_sequence(sequence)
    predict_values = []
    for m in range(5):
        model = SpliceAI.from_preconfigured('10k_drop')
        #10k_2_drop_retry.pth
        #model_path = f'../logs4/10k_1_unet_drop.pth'
        model_path = f'../logs3/10k_{m+1}_drop_retry.pth'
        if os.path.exists:
            model.load_state_dict(torch.load(model_path))
            model.eval()  # 평가 모드로 전환
            pt = model(encoded_dna_sequence)
            pt = F.softmax(pt, dim=-1)
            predict_values.append(pt.detach().numpy())
            break

    predicted_value = np.mean(predict_values, axis=0)
    

    if strand == '-':
        predicted_value = predicted_value[:, ::-1, ::1]

    predicted_value_for_common=np.concatenate((predicted_value[0][:max_distance],predicted_value[0][-max_distance:]))

    acceptor_prob_for_common = predicted_value_for_common[ :, 1]
    donor_prob_for_common = predicted_value_for_common[ :, 2]

    
    predicted_value_for_raw=predicted_value[0][max_distance:max_distance+len(allele)]

    acceptor_prob_for_raw = predicted_value_for_raw[ :, 1]
    donor_prob_for_raw = predicted_value_for_raw[ :, 2]
    
    
    return predicted_value, acceptor_prob_for_common, donor_prob_for_common, acceptor_prob_for_raw, donor_prob_for_raw


def delta_values_with_trace(probs):  ########## YM : 불필요한 인자 전달 제거
    """
    Parameters
    ----------
    probs: tuple
        for example,
        probs tuple value is (acceptor_prob1, acceptor_prob2)

    Returns
    -------
    delta_prob:
    delta_sorted_index:
    delta_sorted_value:

    """
    prob1, prob2 = probs
    
    prob1 = prob1+prob2-prob2 # to match the shapes of prob1 and prob2
    prob2 = prob2+prob1-prob1 # to match the shapes of prob1 and prob2
    
    delta_prob = prob1 - prob2

    delta_sorted_index = np.flip((delta_prob).argsort())
#     delta_sorted_value = delta_prob[delta_sorted_index]
    sorted_ori_values = prob1[delta_sorted_index]
    sorted_mut_values = prob2[delta_sorted_index]
    

    return delta_sorted_index, sorted_ori_values, sorted_mut_values


def filter_by_value(index_common , ori_values_common , mut_values_common, index_raw, ori_values_raw , mut_values_raw, max_distance, view_threshold):
    ########## YM : 불필요한 인자 전달 제거 , index 고려하기 위해 인자에 index 관련 argument 추가
    
    value_list=[]
    index_list=[]
    
    pre_list = []
    post_list = []

    index_for_common = 0
    index_for_raw = 0
    
    value_common = ori_values_common - mut_values_common
    value_raw = ori_values_raw - mut_values_raw
    
    
    while True:
        if len(value_list)==view_threshold:
            break
        
        if index_for_common==value_common.shape[0]:
            candidate_for_common = -10.0
        else:
            candidate_for_common = value_common[index_for_common]
            
        if index_for_raw==value_raw.shape[0]:
            candidate_for_raw = -10.0
        else:
            candidate_for_raw = value_raw[index_for_raw]
        
        if max(candidate_for_common,candidate_for_raw)<=0:
            break
            
        
        if candidate_for_common >= candidate_for_raw:
            if index_common[index_for_common]<max_distance:
                now_index = index_common[index_for_common] - max_distance
            else:
                now_index = index_common[index_for_common] - max_distance + 1
            
            value_list.append(candidate_for_common)
            index_list.append(str(now_index))
            
            ########## YM : pre_list는 이전값 (original seq로 부터 얻어진 값), post_list는 mut로부터 얻어진 값을 저장
            
            pre_list.append(ori_values_common[index_for_common])
            post_list.append(mut_values_common[index_for_common])
            
            index_for_common+=1
        
        else:
            value_list.append(candidate_for_raw)
            index_list.append(str(index_raw[index_for_raw])+' (in alt)')
            
            pre_list.append(ori_values_raw[index_for_raw])
            post_list.append(mut_values_raw[index_for_raw])
            
            index_for_raw+=1
        
    while len(value_list)<view_threshold:
        value_list.append('None')
        index_list.append('None')
    
    return (value_list,index_list,pre_list,post_list)



def view_result(return_above, max_distance, view_threshold):
    (acceptor_prob_for_common_ori, donor_prob_for_common_ori, acceptor_prob_for_raw_ori, donor_prob_for_raw_ori,acceptor_prob_for_common_mut, donor_prob_for_common_mut, acceptor_prob_for_raw_mut, donor_prob_for_raw_mut ) = return_above
    
    dframe = pd.DataFrame()
    
    
    ########## YM : 인자 정리, 데이터프레임에 list 추가
    
    al_sorted_index_common, al_sorted_ori_value_common, al_sorted_mut_value_common = delta_values_with_trace((acceptor_prob_for_common_ori,acceptor_prob_for_common_mut))
    al_sorted_index_raw,    al_sorted_ori_value_raw,    al_sorted_mut_value_raw = delta_values_with_trace((acceptor_prob_for_raw_ori,acceptor_prob_for_raw_mut))
    al_value_list, al_index_list, al_pre_common_list, al_post_common_list = filter_by_value(al_sorted_index_common, al_sorted_ori_value_common, al_sorted_mut_value_common, al_sorted_index_raw,    al_sorted_ori_value_raw,    al_sorted_mut_value_raw, max_distance, view_threshold)
    
    dl_sorted_index_common, dl_sorted_ori_value_common, dl_sorted_mut_value_common = delta_values_with_trace((donor_prob_for_common_ori,donor_prob_for_common_mut))
    dl_sorted_index_raw, dl_sorted_ori_value_raw, dl_sorted_mut_value_raw = delta_values_with_trace((donor_prob_for_raw_ori,donor_prob_for_raw_mut))
    dl_value_list, dl_index_list, dl_pre_common_list, dl_post_common_list = filter_by_value(dl_sorted_index_common, dl_sorted_ori_value_common, dl_sorted_mut_value_common, dl_sorted_index_raw,    dl_sorted_ori_value_raw,    dl_sorted_mut_value_raw, max_distance, view_threshold)

    ag_sorted_index_common, ag_sorted_ori_value_common, ag_sorted_mut_value_common = delta_values_with_trace((acceptor_prob_for_common_mut,acceptor_prob_for_common_ori))
    ag_sorted_index_raw, ag_sorted_ori_value_raw, ag_sorted_mut_value_raw = delta_values_with_trace((acceptor_prob_for_raw_mut,acceptor_prob_for_raw_ori))
    ag_value_list, ag_index_list, ag_pre_common_list, ag_post_common_list = filter_by_value(ag_sorted_index_common, ag_sorted_ori_value_common, ag_sorted_mut_value_common, ag_sorted_index_raw,    ag_sorted_ori_value_raw,    ag_sorted_mut_value_raw, max_distance, view_threshold)
    
    dg_sorted_index_common, dg_sorted_ori_value_common, dg_sorted_mut_value_common = delta_values_with_trace((donor_prob_for_common_mut,donor_prob_for_common_ori))
    dg_sorted_index_raw, dg_sorted_ori_value_raw, dg_sorted_mut_value_raw = delta_values_with_trace((donor_prob_for_raw_mut,donor_prob_for_raw_ori))
    dg_value_list, dg_index_list,dg_pre_common_list, dg_post_common_list = filter_by_value(dg_sorted_index_common, dg_sorted_ori_value_common, dg_sorted_mut_value_common, dg_sorted_index_raw,    dg_sorted_ori_value_raw,    dg_sorted_mut_value_raw, max_distance, view_threshold)
    
    
    dframe[f'pre-mRNA position (Acceptor Loss)'] = al_index_list
    dframe[f'delta score (Acceptor Loss)'] = al_value_list
    dframe[f'pre (Acceptor Loss)'] = al_pre_common_list
    dframe[f'post (Acceptor Loss)'] = al_post_common_list

    dframe[f'pre-mRNA position (Donor Loss)'] = dl_index_list
    dframe[f'delta score (Donor Loss)'] = dl_value_list
    dframe[f'pre (Donor Loss)'] = dl_pre_common_list
    dframe[f'post (Donor Loss)'] = dl_post_common_list

    dframe[f'pre-mRNA position (Acceptor Gain)'] = ag_index_list
    dframe[f'delta score (Acceptor Gain)'] = ag_value_list
    dframe[f'pre (Acceptor Gain)'] = ag_pre_common_list
    dframe[f'post (Acceptor Gain)'] = ag_post_common_list

    dframe[f'pre-mRNA position (Donor Gain)'] = dg_index_list
    dframe[f'delta score (Donor Gain)'] = dg_value_list
    dframe[f'pre (Donor Gain)'] = dg_pre_common_list
    dframe[f'post (Donor Gain)'] = dg_post_common_list
    
    return dframe



def spliceAI_model(loc, ref=None, alt=None, max_distance=5000, view=5, assembly='hg38', verbose=True, todict=False):
    """
    Parameters
    ----------
    loc: locus
        accoding to ucsu coordinate
    ref: str
        default value is None
    alt: str
        default value is None
    max_distance: str
        default value is None
    model:
        default value is spliceai model
    view: int
        default value is 5
    assembly: str
        default value is 'hg38'
        or 'hg19' <- not yet

    Returns
    -------
    delta_common: pandas.DataFrame
        json formatting
    delta_raw_common: pandas.DataFrame
        json formatting

    Examples
    --------
    spliceAI_model(locus('chr11:108236168-108236168+'),ref='AG',alt='G',max_distance=10000,view=100)
    
    
    splice = spliceAI_server(locus('chr11:108279637-108279637+'), ref='TATC', alt='T', max_distance=1000, view=10)
    splice['delta_common']
    splice['delta_raw_common']

    splice = spliceAI_server(locus('chr6:64081870-64081870-'), ref='C', alt='T', strand='-', max_distance=1000, view=5)
    splice['delta_common']
    splice['delta_raw_common']
    """
    try:
        pos = int(loc.chrSta) # 108236168
        start_index=pos-5000-max_distance
        end_index = int(loc.chrEnd)+5000+max_distance
        chrom=loc.chrom

        if loc.strand =='-':
            start_index=start_index

        dna_sequence=locus(f"{chrom}:{str(start_index)}-{str(end_index)}{loc.strand}")
        dna_sequence=dna_sequence.twoBitFrag(assembly).upper()

        if int(loc.chrEnd)-int(loc.chrSta)+1!=len(ref):
            print('Error in end index')
            print('Error index should be: '+str(len(ref)+int(loc.chrSta)-1))
            raise LocusLengthError
        
        
        if dna_sequence[pos-start_index:pos-start_index+len(ref)]!=ref:
            print('Error in positioning')
            print('The hg38 reference allele should be: '+dna_sequence[pos-start_index:pos-start_index+len(ref)])
            for i in range(-10,11):
                print(dna_sequence[pos-start_index+i],end="")
            print()
            print(' '*10+"-")
            raise PositionError

        input_dna_sequence1,input_dna_sequence2=replace_dna_ref_to_alt2(dna_sequence,pos,ref,alt,max_distance)

        predicted_value1, acceptor_prob_for_common1, donor_prob_for_common1, acceptor_prob_for_raw1, donor_prob_for_raw1  = predicted_values(input_dna_sequence1, loc.strand, max_distance, ref)
        predicted_value2, acceptor_prob_for_common2, donor_prob_for_common2, acceptor_prob_for_raw2, donor_prob_for_raw2  = predicted_values(input_dna_sequence2, loc.strand, max_distance, alt)
        
        common_and_raw = view_result((acceptor_prob_for_common1, donor_prob_for_common1, acceptor_prob_for_raw1, donor_prob_for_raw1,acceptor_prob_for_common2, donor_prob_for_common2, acceptor_prob_for_raw2, donor_prob_for_raw2 ),max_distance,view)
        
        common_and_raw = common_and_raw.round(decimals=2)
        if verbose == False:
            common_and_raw = max_sort_dataframe(common_and_raw, common_and_raw.columns[4])
        if todict == True:
            common_and_raw = common_and_raw.fillna(0)
            return common_and_raw.to_dict('index')
        return common_and_raw

    except Exception as e:
        print(traceback.format_exc())
        return e



def spliceai_test(loc, max_distance=5000):
    pos = int(loc.chrSta) # 108236168
    start_index=pos-max_distance-max_distance
    end_index = int(loc.chrEnd)+max_distance+max_distance
    chrom=loc.chrom

    if loc.strand =='-':
        start_index=start_index

    target_locStr = f"{chrom}:{str(start_index)}-{str(end_index)}{loc.strand}"
    print(target_locStr)
    dna_sequence=locus(target_locStr)
    dna_sequence=dna_sequence.twoBitFrag().upper()
    print(len(dna_sequence))
    return dna_sequence

import time
current_time=time.time()
#loc=locus("chr8:140300616-140300616-")
#ref="A"
#alt="C"
#loc=locus("6:31740453-31740453")
#ref="G"
#alt="T"
loc=locus("1:930130-930130")
ref="C"
alt="G"
"""
target_seq = spliceai_test(loc)
target_seq_batch = one_hot_encode_sequence(target_seq)
print(target_seq_batch.shape, "seq shape" )
# 이제 모델에 입력을 넣어 추론할 수 있습니다.
# 예시: 입력 텐서 (batch, channels, sequence_length) 형태
#input_tensor = torch.randn([1, 4, 20005])
output = model(target_seq_batch)
probabilities = F.softmax(output, dim=-1)
print(probabilities)
"""
db= spliceAI_model(loc=loc, ref=ref, alt=alt, max_distance=5000, view=30, assembly='hg38', verbose=True, todict=False)
print(db.iloc[0])
#print(db.columns.tolist())
#print(db[db.columns.tolist()[8:12]])
print(time.time()-current_time)


