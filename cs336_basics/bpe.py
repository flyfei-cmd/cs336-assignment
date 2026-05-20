import regex as re 
from collections import defaultdict, Counter

def init_vocab(special_tokens: list[str]) -> tuple[dict[int, bytes], dict[bytes, int]]:
    """
    初始化 BPE 词汇表。

    词汇表包含 256 个单字节 token（对应 byte 值 0-255），以及额外的特殊 token。

    Args:
        special_tokens: 特殊 token 字符串列表，例如 ["<|endoftext|>"]

    Returns:
        vocab: dict[int, bytes]，从 token ID 到字节序列的映射
        reverse_vocab: dict[bytes, int]，从字节序列到 token ID 的反向映射
    """
    vocab = {}
    reverse_vocab = {}
    for i in range(256):
        vocab[i] = i.to_bytes(1, 'big')
        reverse_vocab[i.to_bytes(1, 'big')] = i
    
    for token in special_tokens:
        vocab[len(vocab)] = token.encode('utf-8')
        reverse_vocab[token.encode('utf-8')] = len(vocab) - 1
    
    return vocab, reverse_vocab 

def pre_tokenize(text: str) -> dict[tuple[bytes,...], int]:
    """
    对文本进行预分词，统计每个 pre-token（以 UTF-8 字节元组表示）的出现次数。

    使用 GPT-2 风格的正则表达式将文本切分为 pre-token，
    再将每个 pre-token 编码为 UTF-8 字节序列，以字节元组作为 key 统计频率。

    Args:
        text: 待分词的 Unicode 字符串

    Returns:
        dict，key 为 tuple[bytes, ...]（pre-token 的 UTF-8 字节元组），
        value 为该 pre-token 在文本中的出现次数
    """
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    tokens = re.finditer(PAT, text)
    token_count_dic = defaultdict(int)
    for token in tokens:
        token_count_dic[tuple(bytes([b]) for b in token.group().encode('utf-8'))] += 1
    return token_count_dic
    
def parse_docs(text_path: str, special_tokens: list[str]) -> dict[tuple[bytes,...], int]:
    """
    读取文本文件，在特殊 token 处分割后，对每段文本进行预分词，
    汇总统计所有 pre-token 的频率。

    在预分词之前，先按特殊 token 对文本进行分割，确保不会有合并跨越特殊 token 边界。

    Args:
        text_path: 训练语料文件路径
        special_tokens: 特殊 token 列表，用于分割文本（如 ["<|endoftext|>"]）

    Returns:
        Counter，key 为 tuple[bytes, ...]（pre-token 的 UTF-8 字节元组），
        value 为该 pre-token 在整个语料中的总出现次数
    """
    with open(text_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    token_count_counter = Counter()

    # split the text with special token 
    pattens = "|".join([re.escape(token) for token in special_tokens])
    texts = re.split(pattens, text)
    for text in texts:
        token_count_counter.update(pre_tokenize(text))

    return token_count_counter

def count_pair(token_count_counter: dict[tuple[bytes,...], int]) -> tuple[dict[tuple[bytes, bytes], int], dict[tuple[bytes, bytes], set[tuple[bytes,...]]]]:
    """
    统计所有 pre-token 中相邻字节对的频率，并记录每个字节对出现在哪些 pre-token 中。

    BPE 训练的核心步骤之一：扫描所有 pre-token，计算每对相邻字节的加权频率
    （权重为该 pre-token 的出现次数），同时维护一个索引，记录每个字节对所在的 pre-token 集合，
    以便后续合并时快速定位需要更新的位置。

    Args:
        token_count_counter: pre-token 频率表，key 为字节元组，value 为出现次数

    Returns:
        pairs_frequency: dict，key 为相邻字节对 (bytes, bytes)，value 为加权频率
        pair_locations: dict，key 为相邻字节对 (bytes, bytes)，
                        value 为包含该字节对的所有 pre-token 的集合
    """
    pairs_frequency = defaultdict(int)
    pair_locations = defaultdict(set)
    
    for token, count in token_count_counter.items():
        for i in range(len(token) - 1):
            pair = (token[i], token[i + 1])
            pairs_frequency[pair] += count
            pair_locations[pair].add(token)

    return pairs_frequency, pair_locations

def merge_pair(pre_token_freqs, pair_freqs, pair_to_pre_tokens, pair, new_token):
    """
    合并指定的字节对，并增量更新所有相关的数据结构。

    Args:
        pre_token_freqs: dict[tuple[bytes, ...], int]，所有 pre-token 的频率表
        pair_freqs: dict[tuple[bytes, bytes], int]，所有相邻字节对的频率表
        pair_to_pre_tokens: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]]，字节对到包含它的 pre-token 集合的索引
        pair: tuple[bytes, bytes]，当前合并的字节对
        new_token: bytes，合并后的新字节序列
    """
    affected_tokens = list(pair_to_pre_tokens[pair])
    
    for old_token in affected_tokens:
        if old_token not in pre_token_freqs:
            continue
        
        f = pre_token_freqs[old_token]
        if f <= 0:
            continue
            
        # 找到所有非重叠的匹配位置
        match_positions = []
        i = 0
        while i < len(old_token) - 1:
            if old_token[i] == pair[0] and old_token[i+1] == pair[1]:
                match_positions.append(i)
                i += 2
            else:
                i += 1
        
        if not match_positions:
            continue
            
        # 1. 完全剥离旧 token 的贡献
        for j in range(len(old_token) - 1):
            p = (old_token[j], old_token[j+1])
            pair_freqs[p] -= f
            if pair_freqs[p] <= 0:
                pair_freqs.pop(p, None)
            if old_token in pair_to_pre_tokens[p]:
                pair_to_pre_tokens[p].remove(old_token)
                
        del pre_token_freqs[old_token]
        
        # 2. 合并：替换非重叠位置
        new_token_list = list(old_token)
        for idx in reversed(match_positions):
            new_token_list[idx:idx+2] = [new_token]
        new_token_tuple = tuple(new_token_list)
        
        # 3. 完全注册新 token 的贡献
        pre_token_freqs[new_token_tuple] = pre_token_freqs.get(new_token_tuple, 0) + f
        for j in range(len(new_token_tuple) - 1):
            new_pair = (new_token_tuple[j], new_token_tuple[j+1])
            pair_freqs[new_pair] = pair_freqs.get(new_pair, 0) + f
            pair_to_pre_tokens[new_pair].add(new_token_tuple)
            
    return new_token



def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # 1. 初始化
    pre_token_frequency = parse_docs(input_path, special_tokens)
    vocab, reverse_vocab = init_vocab(special_tokens)
    merges = []
    
    # 2. 构建初始 pair 统计
    pairs_frequency, pair_locations = count_pair(pre_token_frequency)
    
    # 3. 主循环
    while len(vocab) < vocab_size:
        # 找到频率最高的 pair
        if not pairs_frequency:
            break
        top5 = sorted(pairs_frequency.items(), key=lambda x: (x[1], x[0]), reverse=True)[:5]
        print(f"Round {len(merges) + 1} top pairs: {top5}")
        max_pair = max(pairs_frequency, key=lambda p: (pairs_frequency[p], p))
        
        # 如果这个 pair 频率为 0（或已被减到 0），跳过
        if pairs_frequency[max_pair] <= 0:
            break
        
        # 记录这次 merge
        merges.append(max_pair)
        
        # 创建新 token 并加入词汇表
        new_token = max_pair[0] + max_pair[1]
        new_token_id = len(vocab)
        vocab[new_token_id] = new_token
        reverse_vocab[new_token] = new_token_id
        
        # 4. 增量更新所有数据结构
        merge_pair(pre_token_frequency, pairs_frequency, pair_locations, max_pair, new_token)

    
    return vocab, merges