import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import argparse
import copy
import torch.nn.functional as F
parser = argparse.ArgumentParser(description='sp')
parser.add_argument('--basepath', type=str, default='/home/lyh/weights/hf/vicuna_v13/7B/')
parser.add_argument('--configpath', type=str, default="config.json")
parser.add_argument('--lr', type=float, default=3e-5)
parser.add_argument('--bs', type=int, default=4)
parser.add_argument('--gradient-accumulation-steps', type=int, default=1)
parser.add_argument('--tmpdir', type=str, default='0')
parser.add_argument('--cpdir', type=str, default='0')
args = parser.parse_args()

train_config = {
    "lr": args.lr,
    "bs": args.bs,
    "gradient_accumulation_steps": args.gradient_accumulation_steps,
    "datapath": f"{args.tmpdir}",
    "is_warmup": True,
    "num_epochs": 20,
    # Depending on your data and model size, the larger the model, the higher the sample efficiency. We recommend setting it between 20-40.
    "num_warmup_steps": 2000,
    "total_steps": 800000,
    "p_w": 0.1,
    "ce_w": 0.1,
    "v_w": 1.0,
    "head_w": 0.1,
    "num_workers": 2,
    "embeding": True,
    "act": "No",
    "data_noise": True,
    "noise": "uniform",
    "mean": 0.0,
    "std": 0.2,
    "residual": "true,norm",
    "max_len": 2048,
    # During training, truncating the training sequences means that the larger the setting, the more training data is used, and the better the effect, but it also consumes more VRAM.
    "config_path": args.configpath,
    "b1": 0.9,
    "b2": 0.95,
    "grad_clip": 0.5,
    "show_freq": 1,
    "save_freq": 1
}

import json
from safetensors import safe_open
# from transformers import AutoModelForCausalLM, AutoTokenizer,AutoModelForSequenceClassification
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('/data/sunxh/Llama-2-13b-chat-hf')
# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import torch

import shutil
###
import sys
sys.path.append('/data/sunxh/EAGLE-vocab')
###

torch.backends.cuda.matmul.allow_tf32 = True
from accelerate import Accelerator
from accelerate.utils import set_seed

from accelerate.utils import DistributedDataParallelKwargs

kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
set_seed(0)
accelerator = Accelerator(mixed_precision='bf16',
                          gradient_accumulation_steps=train_config["gradient_accumulation_steps"],
                          kwargs_handlers=[kwargs])

from eagle.model.cnets import Model
from eagle.model.configs import EConfig
# from ..model.cnets import Model
# from ..model.configs import EConfig

from typing import Any, Dict, List

from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
# import accelerate
from math import ceil
from transformers import get_linear_schedule_with_warmup, AutoConfig

if accelerator.is_main_process:
    import wandb
    wandb.init(mode="offline")

baseconfig = AutoConfig.from_pretrained(args.basepath)

TRUE_EXPAND_VOCAB_SIZE = 3627
TRUE_ORIGIN_VOCAB_SIZE = 32000
PAD_ORIGIN_VOCAB_SIZE = 32000
ADJUSTED_EXPAND_IDS_SIZE = ceil(TRUE_EXPAND_VOCAB_SIZE / 256) * 256
PAD_EXPAND_VOCAB_SIZE = PAD_ORIGIN_VOCAB_SIZE + ADJUSTED_EXPAND_IDS_SIZE
MINI_VALUE = 1e-8

head_frozen = torch.nn.Linear(baseconfig.hidden_size, baseconfig.vocab_size, bias=False)

head_expand = torch.nn.Linear(baseconfig.hidden_size, ADJUSTED_EXPAND_IDS_SIZE, bias=False)

device = torch.device("cuda:1")

# # 1. 读取JSON文件
# with open('/data/framework_vllm/zch/dict.json', 'r', encoding='utf-8') as f:
#     rule_dict = json.load(f)

# src_ids = []
# tgt_ids = []

# # 2. 遍历规则并生成 src_ids 和 tgt_ids
# for tgt, src_and_others in rule_dict.items():
#     tgt = int(tgt)
#     if not src_and_others:  # 跳过空list
#         continue
#     src = int(src_and_others[0])  # 取第一个作为 src
#     src_ids.append(src)
#     tgt_ids.append(tgt)

# # 3. 转为 tensor 并搬到GPU
# src_ids = torch.tensor(src_ids, dtype=torch.long, device=device)
# tgt_ids = torch.tensor(tgt_ids, dtype=torch.long, device=device)


try:
    with open(os.path.join(args.basepath, "model.safetensors.index.json"), "r") as f:
        index_json = json.loads(f.read())
        head_path = index_json["weight_map"]["lm_head.weight"]
    with safe_open(os.path.join(args.basepath, head_path),
                   framework="pt",
                   device="cpu") as f:
        tensor_slice = f.get_slice("lm_head.weight")
        vocab_size, hidden_dim = tensor_slice.get_shape()
        tensor = tensor_slice[:, :hidden_dim].float()
except:
    with open(os.path.join(args.basepath, "pytorch_model.bin.index.json"), "r") as f:
        index_json = json.loads(f.read())
        head_path = index_json["weight_map"]["lm_head.weight"]
    weights = torch.load(os.path.join(args.basepath, head_path))
    tensor = weights["lm_head.weight"].float()

head_frozen.weight.data = tensor
head_frozen.eval()

for param in head_frozen.parameters():
    param.requires_grad = False


torch.nn.init.xavier_uniform_(head_expand.weight.data)
head_expand.train()


def save_pkl(value, name):
    import pickle
    with open(name, 'wb') as f:
        pickle.dump(value, f)

def extract_elements(mapping_list): #正确
    """
    通过mapping计算得到pre_max_idx和post_mask_idx
    """
    if not mapping_list:  # 处理空列表情况
        return []
    
    result = []
    result2 = []
    for sublist in mapping_list:
        if len(sublist) < 4:  # 检查子列表格式是否正确
            continue
            
        start = sublist[0]    # 第一个元素作为起始值
        count = sublist[2] - 1  # 第三个元素减1作为数量
        
        if count < 0:  # 如果count小于0，跳过
            continue
            
        # 生成从start开始的count个连续数字
        for i in range(count):
            result.append(start + i)
            result2.append(start + i)
            if i == count - 1:
                result2.append(start + i + 1)
    
    return result, result2

def update_target_p(target_p, mapping):
    """
    移除后缀单词，计算p
    更新 target_p 张量，根据 mapping 中的指令移动值，删除指定维度，并在末尾填充零。
    
    参数:
        target_p (torch.Tensor): 形状为 [4, 84, 153856] 的输入张量
        mapping (torch.Tensor): 形状为 [4, 84, 4] 的映射张量
        
    返回:
        torch.Tensor: 更新后的 target_p，形状仍为 [4, 84, 153856]
    """
    batch_size, num_dims, feature_size = target_p.shape  # 4, 84, 153856
    device = target_p.device
    
    target_p_deepcopy = copy.deepcopy(target_p) ###sxh
    for batch_map in mapping:
        for entry in batch_map:
            if entry[0] != -1:
                entry[0] -= 2 ###sxh
                
    # 遍历每个批次
    for batch in range(batch_size):
        dims_to_delete = set()  # 记录要删除的维度索引
        
        # 遍历 mapping 的第二个维度
        for i in range(num_dims):
            # 检查是否需要提前终止
            if mapping[batch, i, :].sum() == -4:
                break
                
            # 获取 mapping 中的四个值
            a = int(mapping[batch, i, 0])  # 第二个维度的索引
            b = int(mapping[batch, i, 1])  # 第三个维度的源索引
            c = int(mapping[batch, i, 2])  # 用于计算删除维度的偏移量
            d = int(mapping[batch, i, 3])  # 第三个维度的目标索引
            
            # 移动操作, 先计算偏移量, 再找到在扩充词表的对应位置 
            d = (d-TRUE_ORIGIN_VOCAB_SIZE)+baseconfig.vocab_size
            target_p[batch, a, d] = target_p[batch, a, b]
            target_p[batch, a, b] = 0
            #accelerator.print(a, b, d)
            # 计算要删除的维度索引
            for dim in range(a+1, a + c):
                if 0 <= dim < num_dims:
                    dims_to_delete.add(dim)
        
        # 确定保留的维度索引
        dims_to_keep = [dim for dim in range(num_dims) if dim not in dims_to_delete]
        num_remaining_dims = len(dims_to_keep)
        num_padding = num_dims - num_remaining_dims  # 需要填充的维度数
        
        # 提取保留的维度
        if num_remaining_dims > 0:
            retained = target_p[batch, dims_to_keep, :]  # 形状: [num_remaining_dims, 153856]
            retained_deepcopy = target_p_deepcopy[batch, dims_to_keep, :]### sxh
        else:
            # 极端情况：所有维度都被删除（不太可能，但为健壮性考虑）
            retained = torch.empty(0, feature_size, device=device)
        
        # 创建末尾填充的零张量
        if num_padding > 0:
            padding = torch.zeros(num_padding, feature_size, device=device)
            # padding = torch.full((num_padding, feature_size), fill_value=pad_val, device=device)
        else:
            padding = torch.empty(0, feature_size, device=device)
        
        # 拼接保留的维度和填充
        updated_batch = torch.cat([retained, padding], dim=0)  # 形状: [84, 153856]
        updated_batch_deepcopy = torch.cat([retained_deepcopy, padding], dim=0) ###sxh
        
        # 更新 target_p 的当前批次
        target_p[batch] = updated_batch
        target_p_deepcopy[batch] = updated_batch_deepcopy ###sxh
    
    return target_p, target_p_deepcopy###sxh

def get_head_output(hidden_states):
    """
    获取大小词表的head_output
    """
    head_output_frozen = head_frozen(hidden_states)
    # head_output_expand = head_expand(hidden_states.detach())
    head_output_expand = head_expand(hidden_states)
    #head_output = torch.cat((head_output_frozen, head_output_expand), dim=-1)
    return head_output_frozen, head_output_expand

def get_head_output_gate(hidden_states):
    """
    获取大小词表的head_output
    """
    head_output_frozen = head_frozen(hidden_states)
    head_output_expand = head_expand(hidden_states)
    head_output = torch.cat((head_output_frozen, head_output_expand), dim=-1)
    return head_output

def pad_mapping(mapping, max_length, pad_value=-1):
    """
    多batch的mapping填充，保持形状一致，在使用mapping的时候可以用判断若合为-4（无效值），则提前结束
    """
    current_length = len(mapping)
    if current_length < max_length:
        # 创建填充行，每行 4 个 -1
        padding = [[pad_value] * 4 for _ in range(max_length - current_length)]
        return mapping + padding
    return mapping

def mask_out_head(out_head, mask):
    """
    根据掩码mask从 out_head 中选择有效数据，构造一个二维张量。
    去除批次，从(batch_size, seq_len, vocab_size) -> (real_seq_len, vocab_size) real_seq_len是所有批次中的有效token
    
    参数：
        out_head (torch.Tensor): 输入张量，形状为 [batch_size, sequence_len, vocab_size]。
        mask (torch.Tensor): 掩码张量，形状为 [batch_size, sequence_len]，表示有效位置。
    
    返回：
        output (torch.Tensor): 输出张量，形状为 [total_valid_sequences, vocab_size]，
                              其中 total_valid_sequences 是所有 batch 的有效位置总数。
    """
    # 获取维度
    batch_size, sequence_len, vocab_size = out_head.shape
    
    # 存储所有有效数据的列表
    valid_data_list = []
    
    # 遍历每个 batch，提取有效数据
    for batch_idx in range(batch_size):
        # 获取当前 batch 的有效位置索引
        valid_indices = mask[batch_idx].nonzero(as_tuple=False).squeeze(-1)  # 形状 [num_valid]
        
        # 从 out_head 中提取有效数据
        valid_data = out_head[batch_idx, valid_indices]  # 形状 [num_valid, vocab_size]
        
        # 添加到列表
        valid_data_list.append(valid_data)
    
    # 拼接所有有效数据
    output = torch.cat(valid_data_list, dim=0)  # 形状 [total_valid_sequences, vocab_size]
    
    return output

def mask_target(target, mask):
    """
    根据掩码从 target 中选择有效数据，构造一个一维张量。
    target.shape : (batch_size, seq_len) mask.shape: (batch_size, seq_len)
    return.shape : (real_seq_len, )  real_seq_len是从所有批次中提取到的实际返回
    
    参数：
        target (torch.Tensor): 输入张量，形状为 [batch_size, sequence_len]。
        mask (torch.Tensor): 掩码张量，形状为 [batch_size, sequence_len]，表示有效位置。
    
    返回：
        output (torch.Tensor): 输出张量，形状为 [total_valid_sequences]，
                              其中 total_valid_sequences 是所有 batch 的有效位置总数。
    """
    # 获取维度
    batch_size, sequence_len = target.shape
    
    # 存储所有有效数据的列表
    valid_data_list = []
    
    # 遍历每个 batch，提取有效数据
    for batch_idx in range(batch_size):
        # 获取当前 batch 的有效位置索引
        valid_indices = mask[batch_idx].nonzero(as_tuple=False).squeeze(-1)  # 形状 [num_valid]
        
        # 从 target 中提取有效数据
        valid_data = target[batch_idx, valid_indices]  # 形状 [num_valid]
        
        # 添加到列表
        valid_data_list.append(valid_data)
    
    # 拼接所有有效数据
    output = torch.cat(valid_data_list, dim=0)  # 形状 [total_valid_sequences]
    
    return output

def extract_tokens_from_batchs(target: torch.Tensor, valid_indices: torch.Tensor) -> torch.Tensor:
    """
    用valid_indices来提取target输出的token_id, 去除问题部分，填充部分， 特殊词部分;然后去除批次, 返回一个一维的结果
    
    例子：
    target.shape : [4, 84]
    valid_indices.shape : [74, 2]
    
    return.shape: [74]
    """
    # Check input shapes
    if target.dim() != 2:
        raise ValueError(f"Expected target to be 2D, got shape {target.shape}")
    if valid_indices.dim() != 2 or valid_indices.size(1) != 2:
        raise ValueError(f"Expected valid_indices to be of shape [N, 2], got {valid_indices.shape}")
    
    batch_size, feature_dim = target.shape
    num_indices = valid_indices.size(0)
    
    # Extract batch and feature indices
    batch_indices = valid_indices[:, 0]
    feature_indices = valid_indices[:, 1]
    
    # Validate index ranges
    if batch_indices.max() >= batch_size or batch_indices.min() < 0:
        raise ValueError(f"Batch indices out of range [0, {batch_size-1}]")
    if feature_indices.max() >= feature_dim or feature_indices.min() < 0:
        raise ValueError(f"Feature indices out of range [0, {feature_dim-1}]")
    
    # Index into target
    result = target[batch_indices, feature_indices]
    
    return result.contiguous()

def reshape_valid_indices(valid_indices_target: torch.Tensor):
    """
    当batch_size=1时，valid_indices_target为一维数组；为了兼容多batch，需要将valid_indices_target升至两维
    """
    x = valid_indices_target.size(0)
    result = torch.zeros((x, 2), dtype=valid_indices_target.dtype)
    result[:, 1] = valid_indices_target
    return result

def filter_target_ids(target_ids, origin_mask_idx):
    """
    getkacc的辅助函数，现不可用
    根据 origin_mask_idx 过滤 target_ids，丢弃指定索引的值，-1 表示截断处理，
    保留整个序列中未被丢弃的 token，用 0 填充到原始长度。
    
    参数:
        target_ids (torch.Tensor): 形状 [batch_size, seq_len]，输入 token 数据
        origin_mask_idx (torch.Tensor): 形状 [batch_size, seq_len]，掩码值，-1 表示截断，
                                       其他值 X 表示丢弃索引 X-1 的 token
    
    返回:
        torch.Tensor: 形状 [batch_size, seq_len]，过滤后的 token 数据，填充 0
    """
    batch_size, seq_len = target_ids.shape
    device = target_ids.device
    
    # 初始化输出列表和有效长度列表
    filtered_ids = []
    valid_lengths = []
    
    # 遍历 batch 维度
    for i in range(batch_size):
        curr_target = target_ids[i]  # 当前样本的 target_ids
        curr_mask = origin_mask_idx[i]  # 当前样本的 mask
        
        # 初始化保留掩码，覆盖整个序列
        keep_mask = torch.ones(seq_len, dtype=torch.bool, device=device)
        
        # 遍历 mask，处理 -1 和丢弃索引
        for j in range(seq_len):
            if curr_mask[j] == -1:
                break  # 遇到 -1 截断处理
            if curr_mask[j] > 0:  # 有效丢弃索引
                discard_idx = curr_mask[j] - 1
                if discard_idx < seq_len:  # 确保索引不超限
                    keep_mask[discard_idx] = False
        
        # 提取保留的 token
        curr_filtered = curr_target[keep_mask]
        filtered_ids.append(curr_filtered)
        valid_lengths.append(len(curr_filtered))
    
    # 用 0 填充到原始长度
    output_ids = torch.zeros(batch_size, seq_len, dtype=target_ids.dtype, device=device)
    for i in range(batch_size):
        curr_len = valid_lengths[i]
        if curr_len > 0:
            output_ids[i, :curr_len] = filtered_ids[i]
    
    return output_ids

def mask_and_pad(tensor, mask, pre_len):
    """
    getkacc的辅助函数，现不可用
    Args:
        tensor: (batch_size, max_len) 输入张量，索引从0开始，但实际对应pre_len到pre_len+max_len
        mask: (batch_size, sequence_len) 掩码张量，正数值表示要丢弃的索引（需减1），-1表示无效
        pre_len: int，表示起始偏移量
    
    Returns:
        output: (batch_size, max_len) 处理后的张量，保留不在mask中丢弃索引的元素，用0填充
    """
    batch_size, max_len = tensor.shape
    sequence_len = mask.shape[1]
    device = tensor.device
    
    # 创建输出张量，初始化为0
    output = torch.zeros_like(tensor)
    
    for i in range(batch_size):
        # 获取当前batch的mask和tensor
        batch_mask = mask[i]
        batch_tensor = tensor[i]
        
        # 提取mask中的正数值（丢弃索引），并减1得到实际索引
        discard_indices = batch_mask[batch_mask != -1] - 1
        
        # 创建保留掩码，初始化为True（保留所有max_len个位置）
        keep_mask = torch.ones(max_len, dtype=torch.bool, device=device)
        
        # 过滤discard_indices，仅保留在valid_range内的索引
        valid_discard_indices = discard_indices[
            (discard_indices > pre_len) & (discard_indices <= pre_len + max_len)
        ]
        
        # 将valid_discard_indices映射到tensor的相对索引（0到max_len-1）
        if len(valid_discard_indices) > 0:
            relative_discard_indices = valid_discard_indices - (pre_len+1)
            keep_mask[relative_discard_indices] = False
        
        # 提取保留的tensor值
        filtered_tensor = batch_tensor[keep_mask]
        
        # 填充到输出
        output_len = len(filtered_tensor)
        if output_len > 0:
            output[i, :output_len] = filtered_tensor
    
    return output

def calculate_new_mask_idx(mapping):#正确
    """
    根据mapping计算得到new_mask_idx，用来mask新的输入tokens
    """
    new_mask_idx = []
    # 第一个元素直接取 mapping[0][0]
    new_mask_idx.append(mapping[0][0])
    
    diff = 0
    
    # 计算后续元素
    for i in range(1, len(mapping)):
        # 当前元素 = mapping[i][0] - 累加之前的 (mapping[j][2] - 1)
        diff += mapping[i-1][2] - 1
        new_mask_idx.append(mapping[i][0] - diff)
    
    return new_mask_idx

def calculate_origin_mask(loss_mask, mapping):#正确
    """
    根据mapping计算得到origin_mask，用来mask原始输入tokens/hidden_states，从而计算v_loss
    """
    modified_mask = loss_mask.clone()
    
    # 遍历 mapping
    for start_idx, _, count, _ in mapping:
        # 将 [start_idx, start_idx + count) 范围内的值置为 0
        modified_mask[0, start_idx:start_idx + count] = 0
    
    return modified_mask

def extract_specfic_positions(batch_origin_mask_idx: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    # 获取原始输入的非问题部分的特殊词的索引，按batch处理
    batch_size, seq_len = batch_origin_mask_idx.shape

    # 创建 mask，忽略 -1 部分
    mask = torch.zeros((batch_size, seq_len), dtype=torch.int, device=loss_mask.device)
    for i in range(batch_size):
        valid_idx = batch_origin_mask_idx[i][batch_origin_mask_idx[i] != -1]
        mask[i][valid_idx] = 1

    # 计算 res：同时满足 mask 和 loss_mask 的位置
    res = loss_mask * mask

    # 生成每个 token 的位置索引
    indices = torch.arange(seq_len).repeat(batch_size, 1).to(device=loss_mask.device)
    new_tensor = torch.where(res == 1, indices, res)

    # 辅助函数：分组连续非零索引
    def group_adjacent_nonzero(row):
        groups = []
        current = []
        for v in row:
            if v != 0:
                current.append(v.item())
            elif current:
                groups.append(current)
                current = []
        if current:
            groups.append(current)
        return groups

    # 应用到每一行
    grouped = [group_adjacent_nonzero(row) for row in new_tensor]

    # 找出最大分组数和最大组长度
    max_groups = max(len(g) for g in grouped)
    max_len = max(len(item) for g in grouped for item in g)

    # 初始化输出 tensor
    output = torch.full((batch_size, max_groups, max_len), -1, dtype=torch.long, device=loss_mask.device)
    for i, g in enumerate(grouped):
        for j, seq in enumerate(g):
            output[i, j, :len(seq)] = torch.tensor(seq)

    return output

def create_spe_loss_mask(mapping: torch.Tensor, vocab_size: int = PAD_EXPAND_VOCAB_SIZE, cutoff: int = PAD_ORIGIN_VOCAB_SIZE) -> torch.Tensor:
    """
    根据 mapping 创建 spe_loss_mask。

    参数：
        mapping: Tensor, shape (B, L, 4)
                 - mapping[b, l, 0]: 在当前 batch 的 token 绝对位置 pos（0 ~ L-1）
                 - mapping[b, l, 3]: 需要设置为 1 的 vocab id（target_id）
                 - 若 mapping[b, l] 全为 -1，表示该位置为 padding
        vocab_size: int, mask 的总长度，默认 156672
        cutoff: int, 前 cutoff 位置默认设为 1，默认 152064

    返回：
        spe_loss_mask: BoolTensor, shape (B, L, vocab_size)
    """
    B, L, _ = mapping.shape
    device = mapping.device

    # 初始化前 cutoff 位为 1，后面为 0
    spe_loss_mask = torch.zeros((B, L, vocab_size), dtype=torch.bool, device=device)
    spe_loss_mask[:, :, :cutoff] = 1

    for b in range(B):
        for l in range(L):
            row = mapping[b, l]
            if (row == -1).all():
                break  # padding 行，保持前 cutoff 为 1，后面为 0
            pos = int(row[0].item())
            target_id = int(row[3].item())
            target_id = (target_id-TRUE_ORIGIN_VOCAB_SIZE)+PAD_ORIGIN_VOCAB_SIZE
            # 清除 pos 位置 cutoff 后所有值（我们只保留一个 target_id）
            # spe_loss_mask[b, pos, cutoff:] = 0

            # 仅保留该 target_id 为 1（如果合法）
            if cutoff <= target_id < vocab_size:
                spe_loss_mask[b, pos, target_id] = 1

    return spe_loss_mask

def list_files(path):
    datapath = []
    for root, directories, files in os.walk(path):
        for file in files:
            file_path = os.path.join(root, file)
            datapath.append(file_path)
    return datapath


class AddGaussianNoise:
    def __init__(self, mean=0.0, std=0.0):
        self.mean = mean
        self.std = std

    def __call__(self, data):
        tensor = data["hidden_state_big"]
        noise = torch.randn(tensor.size()) * self.std + self.mean
        noisy_tensor = tensor + noise
        data["hidden_state_big"] = noisy_tensor
        return data


class AddUniformNoise:
    def __init__(self, std=0.0):
        self.std = std

    def __call__(self, data):
        tensor = data["hidden_state_big"]
        noise = (torch.rand_like(tensor) - 0.5) * self.std * 512 / tensor.shape[1]
        noisy_tensor = tensor + noise
        data["hidden_state_big"] = noisy_tensor
        return data


class CustomDataset(Dataset):
    def __init__(self, datapath, transform=None):
        self.data = datapath
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        # try:
        data = torch.load(self.data[index])
        # data = torch.load('/data/sunxh/new_ckpt/0/data_30098_new.ckpt')
        new_data = {}
        input_ids = data['input_ids'][:train_config["max_len"]][None, :]
        hidden_state = data['hidden_state'][:train_config["max_len"]][None, :]
        loss_mask = data["loss_mask"][:train_config["max_len"]][None, :]
        input_ids_new = data['input_ids_new'][:train_config["max_len"]][None, :]
        mapping = data["mapping"][:train_config["max_len"]]
        
        # for entry in mapping:
        #     if entry[0] != -1:
        #         entry[0] -= 1 ## sxh 下面的写法没问题，但是由于input_ids要移动一位，所以mapping-1
        mapping_ = copy.deepcopy(mapping) # 不同的计算，mapping移动不一样，pre_mask_idx是应用于hidden_states拼接的，不移位；如果是影响和target做运算的内容，则需要移位
        for entry in mapping_:
            if entry[0] != -1:
                entry[0] -= 1
        new_token_mask = data["new_token_mask"][:train_config["max_len"]].clone().detach()[None, :]
        new_mask_idx = calculate_new_mask_idx(mapping_)[:train_config["max_len"]]
        origin_mask = calculate_origin_mask(loss_mask, mapping_)[:train_config["max_len"]] #sxh 正确 t.decode(data['input_ids'][~origin_mask[0].bool()].tolist())
        del mapping_
        pre_mask_idx, origin_mask_idx = extract_elements(mapping) #sxh 正确 t.decode(data['input_ids'][origin_mask_idx].tolist())
        pre_mask_idx = pre_mask_idx[:train_config["max_len"]]
        origin_mask_idx = origin_mask_idx[:train_config["max_len"]]
        new_mask = new_token_mask.clone().detach()
        new_mask[:, new_mask_idx] = 0
        
        # length_q = data['query_ids'].shape[1]
        attention_mask = [1] * input_ids_new.shape[1]
        loss_mask = loss_mask[0].tolist()
        loss_mask[-1] = 0
        new_token_mask = new_token_mask[0].tolist()
        new_token_mask[-1] = 0
        
        new_mask = new_mask[0].tolist()
        new_mask[-1] = 0
        origin_mask = origin_mask[0].tolist()
        origin_mask[-1] = 0

        input_ids_target = input_ids[:, 1:]
        zeropadding = torch.tensor([[0]])
        input_ids_target = torch.cat((input_ids_target, zeropadding), dim=1)
        
        input_ids_new_target = input_ids_new[:, 1:]
        zeropadding = torch.tensor([[0]])
        input_ids_new_target = torch.cat((input_ids_new_target, zeropadding), dim=1)

        target = hidden_state[:, 1:, :]
        zeropadding = torch.zeros(1, 1, target.shape[2])
        target = torch.cat((target, zeropadding), dim=1)
        
        loss_mask[-1] = 0
        new_token_mask[-1] = 0
        
        new_data["attention_mask"] = attention_mask
        new_data["loss_mask"] = loss_mask
        new_data["target"] = target
        new_data["hidden_state_big"] = hidden_state
        new_data["input_ids"] = input_ids_target
        new_data['input_ids_new'] = input_ids_new_target
        new_data['new_mask'] = new_mask
        new_data['origin_mask'] = origin_mask
        new_data['pre_mask_idx'] = pre_mask_idx
        new_data["mapping"] = mapping
        new_data["new_token_mask"] = new_token_mask
        new_data['origin_mask_idx'] = origin_mask_idx
        new_data['new_mask_idx'] = new_mask_idx

        if self.transform:
            new_data = self.transform(new_data)

        return new_data


class DataCollatorWithPadding:

    def paddingtensor(self, intensors, N):
        B, n, S = intensors.shape
        # padding_tensor = torch.zeros(B, N - n, S,dtype=intensors.dtype)
        padding_tensor = torch.zeros(B, N - n, S)
        outtensors = torch.cat((intensors, padding_tensor), dim=1)
        return outtensors

    def paddingtensor2D(self, intensors, N):
        B, n = intensors.shape
        padding_tensor = torch.full((B, N - n), 0, dtype=intensors.dtype)  # 直接填充 -1
        outtensors = torch.cat((intensors, padding_tensor), dim=1)
        return outtensors

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_length = max(item['hidden_state_big'].shape[1] for item in features)
        true_max_length = max(item['input_ids_new'].shape[1] for item in features)
        batch_input_ids = torch.cat([self.paddingtensor2D(item['input_ids'], max_length) for item in features])
        batch_input_ids_new = torch.cat([self.paddingtensor2D(item['input_ids_new'], true_max_length) for item in features])
        batch_hidden_states = torch.cat([self.paddingtensor(item['hidden_state_big'], max_length) for item in features])
        batch_target = torch.cat([self.paddingtensor(item['target'], max_length) for item in features])
        batch_loss_mask = torch.tensor(
            [item['loss_mask'] + [0] * (max_length - len(item['loss_mask'])) for item in features])
        batch_new_token_mask = torch.tensor(
            [item['new_token_mask'] + [0] * (true_max_length - len(item['new_token_mask'])) for item in features])
        batch_new_mask = torch.tensor(
            [item['new_mask'] + [0] * (true_max_length - len(item['new_mask'])) for item in features])
        batch_origin_mask_idx = torch.tensor(
            [item['origin_mask_idx'] + [-1] * (max_length - len(item['origin_mask_idx'])) for item in features])
        batch_origin_mask = torch.tensor(
            [item['origin_mask'] + [0] * (max_length - len(item['origin_mask'])) for item in features])
        batch_attention_mask = torch.tensor(
            [item['attention_mask'] + [0] * (true_max_length - len(item['attention_mask'])) for item in features])
        batch_pre_mask_idx = torch.tensor(
            [item['pre_mask_idx'] + [-1] * (max_length - len(item['pre_mask_idx'])) for item in features])
        batch_mapping = torch.tensor(
            [pad_mapping(item['mapping'], max_length) for item in features]
        )
        batch_new_mask_idx = torch.tensor(
            [item['new_mask_idx'] + [-1] * (true_max_length - len(item['new_mask_idx'])) for item in features])

        batch = {
            "input_ids": batch_input_ids,
            "input_ids_new": batch_input_ids_new,
            "hidden_states": batch_hidden_states,
            "target": batch_target,
            "attention_mask": batch_attention_mask,
            "loss_mask": batch_loss_mask,
            "new_token_mask":batch_new_token_mask,
            "new_mask": batch_new_mask,
            "origin_mask": batch_origin_mask,
            "pre_mask_idx": batch_pre_mask_idx,
            "mapping": batch_mapping,
            "origin_mask_idx": batch_origin_mask_idx,
            "new_mask_idx": batch_new_mask_idx
        }
        return batch


def top_accuracy(output, target, topk=(1,)):
    # output.shape (bs, num_classes), target.shape (bs, )
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k)
        return res


class DynamicCBLoss(nn.Module):
    def __init__(self, num_classes, beta=0.999, gamma=3.0):
        super(DynamicCBLoss, self).__init__()
        self.num_classes = num_classes
        self.beta = beta
        self.gamma = gamma
        
        # 注册一个 buffer 来记录全局见过的类别分布，模型保存时它也会被保存
        self.register_buffer('class_counts', torch.ones(num_classes)) 

    def forward(self, logits, labels):
        # 1. 动态统计当前 batch 的类别并更新到全局计数
        # 确保 labels 是 long 类型
        current_counts = torch.bincount(labels, minlength=self.num_classes).float()
        self.class_counts += current_counts

        # 2. 计算有效样本数权重: (1 - beta) / (1 - beta^n)
        effective_num = 1.0 - torch.pow(self.beta, self.class_counts)
        weights = (1.0 - self.beta) / (effective_num + 1e-8)
        
        # 3. 归一化权重，使当前 batch 的 Loss 量级稳定
        weights = weights / weights.sum() * self.num_classes
        
        # 4. 计算 Focal Loss 核心逻辑 (也可以换成标准 CE)
        ce_loss = F.cross_entropy(logits, labels, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_weight = (1 - pt) ** self.gamma
        
        # 5. 结合类别权重
        batch_weights = weights[labels]
        loss = batch_weights * focal_weight * ce_loss
        del batch_weights, focal_weight
        return loss.mean()

def compute_loss(target, target_p, predict, origin_mask, new_mask, mapping, new_token_mask, isdebug=False):
    # 计算ploss
    head_output_frozen, head_output_expand = get_head_output(predict)
    out_logp = nn.LogSoftmax(dim=2)(head_output_frozen)

    with torch.no_grad():
        #spec_loss_mask = create_spe_loss_mask(mapping)
        target_p_copy = copy.deepcopy(target_p)
        #target_p_copy = target_p
        #target_p_copy = target_p_copy * spec_loss_mask
        mapping_ = copy.deepcopy(mapping) #sxh
        target_p_copy, target_p_ = update_target_p(target_p_copy, mapping_) ###sxh
        del mapping_
        target_p_copy = target_p_copy[:, :torch.cat((head_output_frozen, head_output_expand), dim=-1).shape[1], :]

    num_classes = PAD_EXPAND_VOCAB_SIZE - PAD_ORIGIN_VOCAB_SIZE

    # one-hot标签转索引
    with torch.no_grad():
        is_all_zero = (target_p_copy[:, :, PAD_ORIGIN_VOCAB_SIZE:].sum(-1) == 0)  # [bs, seq]
        label_idx = target_p_copy[:, :, PAD_ORIGIN_VOCAB_SIZE:].argmax(-1)
        label_idx[is_all_zero] = PAD_EXPAND_VOCAB_SIZE - PAD_ORIGIN_VOCAB_SIZE - 1      # None类索引
    
    
    # ce_loss = class_criterion(head_output_expand.reshape(-1, num_classes), label_idx.reshape(-1))
    # ce_loss = class_criterion(head_output_expand.reshape(-1, num_classes)[new_token_mask.squeeze().bool()], label_idx[new_token_mask.squeeze(-1).bool()]) ###sxh
    # class_criterion = torch.nn.CrossEntropyLoss()
    # ce_loss = class_criterion(head_output_expand[new_token_mask.squeeze(-1).bool()], label_idx[new_token_mask.squeeze(-1).bool()])
    class_criterion = DynamicCBLoss(num_classes=ADJUSTED_EXPAND_IDS_SIZE, beta=0.999, gamma=2.0).cuda()
    # class_criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    mask = new_token_mask.squeeze(-1).bool()
    ce_loss = class_criterion(head_output_expand[mask], label_idx[mask])



    # plogp = target_p_copy[:, :, :PAD_ORIGIN_VOCAB_SIZE] * out_logp 

    plogp = target_p_[:, :torch.cat((head_output_frozen, head_output_expand), dim=-1).shape[1], :PAD_ORIGIN_VOCAB_SIZE] * out_logp ### sxh
    del target_p_copy, target_p_
    ploss = -torch.sum(torch.sum(new_token_mask * plogp, 2)) / (new_token_mask.sum() + 1e-5)
    
    with torch.no_grad():
        pred_label_idx = head_output_expand.argmax(dim=-1)
        spec_valid_mask = (label_idx != PAD_EXPAND_VOCAB_SIZE - PAD_ORIGIN_VOCAB_SIZE - 1)
        equal = (pred_label_idx == label_idx) & spec_valid_mask
        accuracy = equal[new_token_mask.squeeze().bool()].sum().item() / spec_valid_mask[new_token_mask.squeeze().bool()].sum().item() if spec_valid_mask[new_token_mask.squeeze().bool()].sum() > 0 else 0.0

        ## fix origin_mask and new_mask, let new_mask answer part all true
        shifted_mask = torch.cat([origin_mask[:, 1:], torch.zeros(origin_mask.size(0), 1, dtype=origin_mask.dtype, device=origin_mask.device)], dim=1)
        # 与原 mask 按位或
        origin_mask_new = origin_mask | shifted_mask
        # 找到每行第一个 1 的索引
        first_one_idx = (origin_mask_new == 1).float().cumsum(dim=1).eq(1)
        # 将第一个 1 置 0
        origin_mask_new = origin_mask_new.masked_fill(first_one_idx, 0)

        shifted_new_mask = torch.cat([new_mask[:, 1:], torch.zeros(new_mask.size(0), 1, dtype=new_mask.dtype, device=new_mask.device)], dim=1)
        # 与原 mask 按位或
        new_mask_new = new_mask | shifted_new_mask
        # 找到每行第一个 1 的索引
        first_one_idx = (new_mask_new == 1).float().cumsum(dim=1).eq(1)
        # 将第一个 1 置 0
        new_mask_new = new_mask_new.masked_fill(first_one_idx, 0)
    # 计算vloss
    masked_target = target[origin_mask_new.bool()] ### sxh #head_frozen(target[origin_mask.bool()]).argmax(-1)
    masked_predict = predict[new_mask_new.bool()] ### sxh #head_frozen(predict[new_mask.bool()]).argmax(-1)
    
    vloss = criterion(masked_predict, masked_target)
    # vloss = torch.sum(torch.mean(vloss, 1)) / (torch.ones_like(valid_indices_predict[:,1]).sum() + 1e-5)
    vloss = torch.sum(torch.mean(vloss, 1)) / (origin_mask_new.sum() + 1e-5) ### sxh
    # assert origin_mask.sum() == torch.ones_like(valid_indices_predict[:,1]).sum()

    one_hot  = torch.nn.functional.one_hot(pred_label_idx, num_classes=head_output_expand.shape[-1])
    #one_hot[..., -1] = 0
    out_head = torch.cat((head_output_frozen, one_hot), dim=-1)

    

    if isdebug is True:
        return vloss, ploss, ce_loss, out_head, accuracy
    else:
        return vloss, ploss, ce_loss, out_head


"""
getkacc方法目前实现方案存在问题, 不要用
"""
@torch.no_grad()
def getkacc(model, data, max_length=5):
    def generate(hidden_states, input_ids, pre_mask_idx, max_length=4, use_cache=True):
        if use_cache:
            past_key_values = None
            for i in range(max_length):
                if past_key_values != None:
                    out_hidden, past_key_values = model(last_hidden, input_ids=token, pre_mask_idx=pre_mask_idx, 
                                                        past_key_values=past_key_values, use_cache=True)
                else:
                    out_hidden, past_key_values = model(hidden_states, input_ids=input_ids, pre_mask_idx=pre_mask_idx, use_cache=True)
                last_hidden = out_hidden[:, -1:]
                last_headout = get_head_output(last_hidden)
                token = torch.argmax(last_headout, dim=-1)
                input_ids = torch.cat((input_ids, token), dim=1)
        else:
            raise NotImplementedError

        return input_ids

    hidden_states = data["hidden_states"]
    input_ids = data["input_ids_new"]
    new_mask = data["new_mask"]
    origin_mask_idx = data["origin_mask_idx"]
    new_mask_idx = data["new_mask_idx"]
    pre_mask_idx = data["pre_mask_idx"]
    target = data["target"]
    total = [0 for _ in range(max_length)]
    correct = [0 for _ in range(max_length)]
    bs, seq_len = input_ids.shape[0], input_ids.shape[1]
    target_headout = head_frozen(target)
    target_ids = target_headout.argmax(dim=2)
    target_ids = filter_target_ids(target_ids, origin_mask_idx)

    for pre_len in range(1, seq_len):
        if new_mask[:, pre_len].sum() == 0:
            continue
        # copy a new tensor to avoid inplace operation
        pre_hidden_states = torch.clone(hidden_states).detach()
        pre_input_ids = input_ids[:, :pre_len]
        outs = generate(pre_hidden_states, pre_input_ids, pre_mask_idx, max_length=max_length)
        generate_ids = outs[:, pre_len:]
        generate_ids = mask_and_pad(generate_ids, new_mask_idx, pre_len)
        for bid in range(bs):
            for k in range(max_length):
                if new_mask[bid, pre_len + k] == 0:
                    break
                if pre_len + k >= seq_len:
                    break
                total[k] += 1
                if generate_ids[bid, k] == 0:
                    break
                if generate_ids[bid, k] == target_ids[bid, pre_len + k - 1]:
                    correct[k] += 1
                else:
                    for kk in range(k + 1, max_length):
                        total[kk] += 1
                    break

    acc = [correct[i] / total[i] for i in range(len(correct))]
    return acc


if train_config["data_noise"]:
    if train_config["noise"] == "uniform":
        aug = AddUniformNoise(std=train_config["std"])
    else:
        aug = AddGaussianNoise(mean=train_config["mean"], std=train_config["std"])
else:
    aug = None

datapath = list_files(train_config["datapath"])

traindatapath = datapath[:int(len(datapath) * 0.95)]
# traindatapath = datapath[int(len(datapath) * 0.0):int(len(datapath) * 0.025)]
testdatapath = datapath[int(len(datapath) * 0.95):]
# testdatapath = datapath[:int(len(datapath) * 0.05)]
# traindatapath = [datapath[0]] ########################################################################################
# testdatapath = [datapath[0]]

traindataset = CustomDataset(traindatapath, transform=aug)
testdataset = CustomDataset(testdatapath)
train_loader = DataLoader(traindataset, batch_size=train_config["bs"], shuffle=True,
                          collate_fn=DataCollatorWithPadding(), num_workers=train_config["num_workers"],
                          pin_memory=True, drop_last=True)
test_loader = DataLoader(testdataset, batch_size=train_config["bs"], shuffle=False,
                         collate_fn=DataCollatorWithPadding(), num_workers=train_config["num_workers"], pin_memory=True)

if accelerator.is_main_process:
    if not os.path.exists(args.cpdir):
        os.makedirs(args.cpdir)

config = EConfig.from_pretrained(train_config["config_path"])
model = Model(config, true_origin_vocab_size=TRUE_ORIGIN_VOCAB_SIZE, true_expand_vocab_size=TRUE_EXPAND_VOCAB_SIZE, load_emb=True, path=args.basepath)

criterion = nn.SmoothL1Loss(reduction="none")
# optimizer = optim.AdamW(model.parameters(), lr=train_config["lr"], betas=(train_config["b1"], train_config["b2"]))

optimizer = optim.AdamW([{'params':model.parameters()}, {'params':head_expand.parameters()}], lr=train_config["lr"], betas=(train_config["b1"], train_config["b2"]))

num_epochs = train_config["num_epochs"]
num_warmup_steps = train_config["num_warmup_steps"]
total_steps = train_config["total_steps"]
is_warmup = train_config["is_warmup"]
min_loss = float("inf")

# total_epochs = 20
# total_steps = total_epochs * 12424

# num_warmup_steps = int(0.2 * total_steps)



if is_warmup:
    print (f"Wamup start with num_warmup_steps:{num_warmup_steps}, num_training_steps:{total_steps}")
    
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps,
                                                num_training_steps=total_steps)
    model, head_frozen, head_expand, optimizer, train_loader, test_loader, scheduler = accelerator.prepare(
        model, head_frozen, head_expand, optimizer, train_loader, test_loader, scheduler
    )
else:
    model, head_frozen, head_expand, optimizer, train_loader, test_loader = accelerator.prepare(
        model, head_frozen, head_expand, optimizer, train_loader, test_loader
    )



"""
加载检查点，如果检查点为""，跳过加载
"""
import re
# checkpoint_path = "/data/framework_vllm/zch/checkpoint/checkpoint_use_diff_vocab_1"
# checkpoint_path = "/data/framework_vllm/cxl/checkpoint/checkpoint_stryg3/"

checkpoint_path = "/data/sunxh/trained-weight/vocab/state_16" 
# accelerator.load_state(checkpoint_path)
from safetensors.torch import load_file
accelerator.unwrap_model(model).load_state_dict(load_file(os.path.join(checkpoint_path, "model.safetensors")))
accelerator.unwrap_model(head_frozen).load_state_dict(load_file(os.path.join(checkpoint_path, "model_1.safetensors")))
accelerator.unwrap_model(head_expand).load_state_dict(load_file(os.path.join(checkpoint_path, "model_2.safetensors")))
# w = {'weight':torch.nn.init.xavier_normal_(torch.empty(3840,5120))}
# accelerator.unwrap_model(head_expand).load_state_dict(w)
# breakpoint()
# accelerator.print(f"Loaded checkpoint from {checkpoint_path}")
# start_epoch = 0
# scheduler.scheduler.last_epoch = 0

# checkpoint_path = ""
# if checkpoint_path != "":
#     subdirs = [d for d in os.listdir(checkpoint_path) if os.path.isdir(os.path.join(checkpoint_path, d))]
#     if len(subdirs) != 1:
#         raise ValueError("Expected exactly one subdirectory in checkpoint path")
#     subdir = subdirs[0]
    
#     match = re.search(r'\d+$', subdir)
#     if match:
#         start_epoch = match.group()
#         start_epoch = int(start_epoch)+1
#     checkpoint_path = os.path.join(checkpoint_path, subdir)
#     if os.path.exists(checkpoint_path):
#         accelerator.load_state(checkpoint_path)
#         accelerator.print(f"Loaded checkpoint from {checkpoint_path}")
#     else:
#         accelerator.print(f"No checkpoint found at {checkpoint_path}, starting from scratch")
#         raise FileNotFoundError("检查检查点文件是否存在")
# else:
#     start_epoch = 0
for epoch in range(num_epochs + 1):
    top_3acc = [0 for _ in range(3)]
    correct = 0
    total = 0
    epoch_loss = 0
    num_batches = 0
    model.train()
    spec_num = 0
    total_num = 0
    ploss_sum = 0
    vloss_sum  = 0
    celoss_sum =0
    loss_sum=0
    step = 0
    avg_spec_sum = 0
    predict_avg_spec_sum = 0
    spec_accuracy_sum = 0
    with tqdm(train_loader) as tepoch:
        tepoch.set_description(f"Training/epoch {epoch}")
        for data in tepoch:
            with accelerator.accumulate(model):
                optimizer.zero_grad()

                predict = model(data["hidden_states"], input_ids=data["input_ids_new"], pre_mask_idx=data["pre_mask_idx"], attention_mask=data["attention_mask"])
                with torch.no_grad():
                    target_head = head_frozen(data["target"])
                    target_p = nn.Softmax(dim=2)(target_head)
                    # mini_value_to_pad = torch.full((target_head.shape[0], target_head.shape[1], ADJUSTED_EXPAND_IDS_SIZE), MINI_VALUE, device=target_head.device)
                    mini_value_to_pad = torch.full((target_head.shape[0], target_head.shape[1], ADJUSTED_EXPAND_IDS_SIZE), 0, device=target_head.device)
                    target_p = torch.cat([target_p, mini_value_to_pad], dim=-1)    
                    # target_p = nn.Softmax(dim=2)(target_p)
                    target_p = target_p.detach()
                loss_mask = data["new_mask"][:, :, None] #sxh 正确 新分词下专有名词位置mask为0, t.decode(data['input_ids_new'][0][data["new_mask"][0].bool()])
                new_token_mask = data["new_token_mask"][:, :, None]
                
                vloss, ploss, celoss, out_head,  spec_accuracy= compute_loss(target=data["target"], target_p=target_p, predict=predict, origin_mask=data['origin_mask'], 
                                                    new_mask=data['new_mask'], mapping=data['mapping'], new_token_mask=new_token_mask, isdebug=True) ##sxh t.decode(data['input_ids'][0][data['origin_mask'][0].bool()])
                
                loss = train_config["v_w"] * vloss + train_config["p_w"] * ploss + train_config["ce_w"] * celoss
                # loss = celoss #train_config["ce_w"] * celoss

                # loss.backward()
                accelerator.backward(loss)
                accelerator.clip_grad_value_(head_expand.parameters(), train_config["grad_clip"])
                # accelerator.clip_grad_value_(model.parameters(), train_config["grad_clip"])
                optimizer.step()


                ploss_sum  += ploss
                vloss_sum += vloss
                # avg_spec_sum += avg_spec
                celoss_sum += celoss
                spec_accuracy_sum += spec_accuracy
                loss_sum += loss
                if is_warmup:
                    scheduler.step()

            with torch.no_grad():
                _, predicted = torch.max(out_head[:, :, :PAD_ORIGIN_VOCAB_SIZE], 2)
                _, predicted2 = torch.max(out_head[:, :, PAD_ORIGIN_VOCAB_SIZE:], 2)

                _, target = torch.max(target_head, 2)
                real_token_mask = data["input_ids_new"].bool()

                #只统计回答中的内容，剔除问题
                nm = new_token_mask.squeeze(-1).bool() 
                final_mask = real_token_mask & nm 
                #predicted_after_mask = predicted[real_token_mask]
                predicted_after_mask = predicted2[final_mask]

                spec_num += (predicted_after_mask != PAD_EXPAND_VOCAB_SIZE - PAD_ORIGIN_VOCAB_SIZE - 1).sum().item()
                total_num += predicted_after_mask.shape[0]

                ct = loss_mask.sum().item()

                masked_target = target[data['origin_mask'].bool()] ### sxh
                masked_predict = predicted[data['new_mask'].bool()] ### sxh 
                cc = (masked_target == masked_predict).sum().item()
                out_head = out_head[data['new_mask'].bool()]### sxh
                target = target[data['origin_mask'].bool()] ### sxh
                
                # topkacc = top_accuracy(out_head, target, (1, 2, 3))
                topkacc = top_accuracy(out_head[..., :PAD_ORIGIN_VOCAB_SIZE], target, (1, 2, 3)) ### sxh
                for top_i in range(len(topkacc)):
                    top_3acc[top_i] += topkacc[top_i]
                total += ct
                correct += cc
            step += 1
            if accelerator.is_main_process and ct != 0:
                logdict = {"train/lr": optimizer.optimizer.param_groups[0]["lr"], "train/vloss": vloss.item(),
                        "train/ploss": ploss.item(), "train/loss": loss.item(), "train/acc": cc / ct}
                for id, i in enumerate(top_3acc):
                    logdict[f'train/top_{id + 1}_acc'] = topkacc[id].item() / ct
                wandb.log(logdict)
                # for id,i in enumerate(top_3acc):
                #     wandb.log({f'train/top_{id+1}_acc':topkacc[id].item()/ct})
            tepoch.set_postfix(step=scheduler.scheduler.last_epoch, lr=optimizer.optimizer.param_groups[0]["lr"], loss=loss_sum.item()/step, vloss=vloss_sum.item()/step, ploss= ploss_sum.item()/step, acc=correct / total,  \
                               spec_ratio=spec_num/total_num, spec_accuracy_mean = spec_accuracy_sum/step, spec_accuracy = spec_accuracy, celoss = celoss_sum.item()/step)
            
            epoch_loss += loss.item()
            num_batches += 1
            del ploss, vloss, celoss, spec_accuracy
            
           
       

    correct, total = torch.tensor(correct).cuda(), torch.tensor(total).cuda()
    correct, total = accelerator.gather_for_metrics((correct, total))
    correct, total = correct.sum().item(), total.sum().item()
    epoch_loss /= num_batches
    top_3acc = accelerator.gather_for_metrics(top_3acc)
    if accelerator.is_local_main_process:
        for id, i in enumerate(top_3acc):
            wandb.log({f'train/epochtop_{id + 1}_acc': i.sum().item() / total})
            print(f'optimizer.optimizer.param_groups[0]["lr"]={optimizer.optimizer.param_groups[0]["lr"]}')
            print(f'train/epochtop_{id + 1}_acc: {i.sum().item() / total}')
    if accelerator.is_local_main_process:
        print('Epoch [{}/{}], Loss: {:.4f}'.format(epoch + 1, num_epochs, epoch_loss))
        print('Train Accuracy: {:.2f}%'.format(100 * correct / total))
        print(f"Number of predicted specific tokens : {spec_num}, specific ratio : {spec_num/total_num}")
        wandb.log({"train/epochacc": correct / total, "train/epochloss": epoch_loss})
        # 记录 test_loss 和 test_acc 到 log.txt
        log_file = os.path.join(args.cpdir, "log.txt")
        log_entry = f"Train Epoch [{epoch + 1}/{num_epochs}], Loss: {epoch_loss:.4f}, Train Accuracy: {100 * correct / total:.2f}, number of predicted specific tokens : {spec_num}, specific ratio : {spec_num/total_num:.4f}"
        
        # 检查文件是否存在，若存在则追加空行
        try:
            if os.path.exists(log_file):
                with open(log_file, "a") as f:
                    f.write("\n")  # 空一行
                    f.write(log_entry)
            else:
                with open(log_file, "w") as f:
                    f.write(log_entry)
            print(f"已记录到 {log_file}: {log_entry.strip()}")
        except Exception as e:
            print(f"写入 {log_file} 时出错: {e}")
    # assert False
    if (epoch + 1) % train_config["show_freq"] == 0:
        top_3acc = [0 for _ in range(3)]
        correct = 0
        total = 0
        epoch_loss = 0
        epoch_vloss = 0 ###sxh
        epoch_ploss = 0 ###sxh
        epoch_celoss = 0 ###sxh
        num_batches = 0
        model.eval()
        spec_accuracy_sum = 0

        k_acc = [[] for i in range(5)]
        for batch_idx, data in enumerate(tqdm(test_loader)):
            with torch.no_grad():
                # if batch_idx < 10:
                #     acces = getkacc(model, data, max_length=5)
                #     for i in range(len(acces)):
                #         k_acc[i].append(acces[i])
                # data = torch.load('/data/framework_vllm/sxh/EAGLE/data_temp/data0.pt')
                # data['pre_mask_idx'] = torch.full_like(data['hidden_states'], fill_value=-1)
                predict = model(data["hidden_states"], input_ids=data["input_ids_new"],
                                pre_mask_idx=data["pre_mask_idx"], attention_mask=data["attention_mask"])
                target_head = head_frozen(data["target"])
                target_p = nn.Softmax(dim=2)(target_head)
                zeros_to_pad = torch.zeros(target_head.shape[0], target_head.shape[1], ADJUSTED_EXPAND_IDS_SIZE).to(target_head.device)
                target_p = torch.cat([target_p, zeros_to_pad], dim=-1)        
                target_p = target_p.detach()

                loss_mask = data["new_mask"][:, :, None]
                new_token_mask = data["new_token_mask"][:, :, None]
                vloss, ploss, ce_loss, out_head, spec_accuracy = compute_loss(target=data["target"], target_p=target_p, predict=predict, origin_mask=data["origin_mask"], 
                                                      new_mask=data["new_mask"], mapping=data["mapping"], new_token_mask=new_token_mask, isdebug=True)
                avg_spec = 0
                loss = train_config["v_w"] * vloss + train_config["p_w"] * ploss + train_config["ce_w"] * ce_loss

                _, predicted = torch.max(out_head[:, :, :PAD_ORIGIN_VOCAB_SIZE], 2)
                _, predicted2 = torch.max(out_head[:, :, PAD_ORIGIN_VOCAB_SIZE:], 2)
                _, target = torch.max(target_head, 2)

                ct = loss_mask.sum().item()
                
                # valid_indices_target = torch.nonzero(data['origin_mask'].squeeze(0)).squeeze(1)
                # valid_indices_predict = torch.nonzero(data['new_mask'].squeeze(0)).squeeze(1)
                
                # if valid_indices_target.dim() == 1:
                #     valid_indices_target = reshape_valid_indices(valid_indices_target)
                #     valid_indices_predict = reshape_valid_indices(valid_indices_predict)
                
                # masked_target = extract_tokens_from_batchs(target, valid_indices_target)
                # masked_predict = extract_tokens_from_batchs(predicted, valid_indices_predict)
                masked_target = target[data['origin_mask'].bool()] ### sxh
                masked_predict = predicted[data['new_mask'].bool()] ### sxh
                cc = (masked_target == masked_predict).sum().item()
                # out_head = mask_out_head(out_head, data['new_mask'])
                # target = mask_target(target, data['origin_mask'])
                out_head = out_head[data['new_mask'].bool()]### sxh
                target = target[data['origin_mask'].bool()] ### sxh
                
                # topkacc = top_accuracy(out_head, target, (1, 2, 3))
                topkacc = top_accuracy(out_head[..., :PAD_ORIGIN_VOCAB_SIZE], target, (1, 2, 3)) ### sxh
                for top_i in range(len(topkacc)):
                    top_3acc[top_i] += topkacc[top_i]
                total += ct
                correct += cc
                spec_accuracy_sum += spec_accuracy
            epoch_loss += loss.item()
            epoch_vloss += (train_config["v_w"] * vloss).item()
            epoch_ploss += (train_config["p_w"] * ploss).item()
            epoch_celoss += (train_config["ce_w"] * ce_loss).item()
            num_batches += 1

        # mean_acces = []
        # for id, i in enumerate(k_acc):
        #     mean_acc = np.array(i).mean()
        #     mean_acc = torch.tensor(mean_acc).cuda()
        #     mean_acces.append(mean_acc)

        # mean_acces = accelerator.gather_for_metrics(mean_acces)
        # if accelerator.is_local_main_process:
        #     for id, i in enumerate(mean_acces):
        #         mean_acc = i.mean().item()
        #         wandb.log({f"test/{id}_acc": mean_acc})
        #         print(f"test/{id}_acc: {mean_acc}")

        correct, total = torch.tensor(correct).cuda(), torch.tensor(total).cuda()
        correct, total = accelerator.gather_for_metrics((correct, total))
        correct, total = correct.sum().item(), total.sum().item()
        top_3acc = accelerator.gather_for_metrics(top_3acc)
        if accelerator.is_local_main_process:
            for id, i in enumerate(top_3acc):
                wandb.log({f'test/top_{id + 1}_acc': i.sum().item() / total})
                print(f'test/epochtop_{id + 1}_acc: {i.sum().item() / total}')
        epoch_loss /= num_batches
        epoch_vloss /= num_batches
        epoch_ploss /= num_batches
        epoch_celoss /= num_batches
        spec_accuracy = spec_accuracy_sum/num_batches
        
        
        if accelerator.is_local_main_process:
            print('Test Epoch [{}/{}], Loss: {:.4f}, vloss: {:.4f}, ploss: {:.4f}, celoss: {:.4f}'.format(epoch + 1, num_epochs, epoch_loss, epoch_vloss, epoch_ploss, epoch_celoss))
            print('Test Accuracy: {:.2f}%'.format(100 * correct / total))
            print('Test Sepc Accuracy: {:.2f}%'.format(100 * spec_accuracy))
            #print('Test avg_spec: {:.5f}%'.format(avg_spec.item()))
            wandb.log({"test/epochacc": correct / total, "test/epochloss": epoch_loss})
            # assert False
            if (epoch + 1) % train_config["save_freq"] == 0:
                # if epoch_loss < min_loss:
                if True:
                    min_loss = epoch_loss
                    # 定义当前保存的检查点文件夹路径
                    current_checkpoint = f"{args.cpdir}/state_{epoch}"
                    
                    # 删除 args.cpdir 中其他 state_* 文件夹
                    for folder_name in os.listdir(args.cpdir):
                        folder_path = os.path.join(args.cpdir, folder_name)
                        # 确保是文件夹且以 state_ 开头，且不是当前正在保存的文件夹
                        if os.path.isdir(folder_path) and folder_name.startswith("state_") and folder_path != current_checkpoint:
                            try:
                                shutil.rmtree(folder_path)
                                print(f"已删除旧检查点文件夹: {folder_path}")
                            except Exception as e:
                                print(f"删除旧检查点文件夹 {folder_path} 时出错: {e}")
                    
                    # 保存当前检查点
                    accelerator.save_state(output_dir=current_checkpoint)
                    print(f"已保存新检查点: {current_checkpoint}")
                    
                    # 记录 test_loss 和 test_acc 到 log.txt
                    log_file = os.path.join(args.cpdir, "log.txt")
                    log_entry = f"Test Epoch [{epoch+1}/{num_epochs}]: test_loss={epoch_loss:.4f}, test_acc={100 * correct / total:.2f}\n"
                    
                    # 检查文件是否存在，若存在则追加空行
                    try:
                        if os.path.exists(log_file):
                            with open(log_file, "a") as f:
                                f.write("\n")  # 空一行
                                f.write(log_entry)
                        else:
                            with open(log_file, "w") as f:
                                f.write(log_entry)
                        print(f"已记录到 {log_file}: {log_entry.strip()}")
                    except Exception as e:
                        print(f"写入 {log_file} 时出错: {e}")
