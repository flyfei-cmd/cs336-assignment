from __future__ import annotations
import regex as re 
import os
from collections.abc import Iterable, Iterator
from typing import BinaryIO
from concurrent.futures import ProcessPoolExecutor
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

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    将文件划分为可独立进行分词统计的块，确保边界落在特殊 token 处。
    如果边界重叠，返回的块数可能少于期望值。
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # 获取文件的总字节大小
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # 在文件字节空间内均匀生成分块初始边界
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # 每次向前读取 4KB

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # 移动到估计边界
        while True:
            mini_chunk = file.read(mini_chunk_size)

            # 如果读到文件末尾，该边界直接对齐到文件结尾
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # 寻找特殊 token
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # 去重并排序，确保边界单调递增且不重复
    return sorted(set(chunk_boundaries))

def pre_tokenize_chunk_file(
    text_path: str,
    start: int,
    end: int,
    special_tokens: list[str],
) -> dict[tuple[bytes, ...], int]:
    """
    子进程执行的任务：打开文件，seek 到指定字节偏移量，读取数据并进行预分词统计。
    """
    pattens = "|".join([re.escape(token) for token in special_tokens])
    
    with open(text_path, 'rb') as f:
        f.seek(start)
        chunk_bytes = f.read(end - start)
        chunk_text = chunk_bytes.decode('utf-8', errors='ignore')
        
    texts = re.split(pattens, chunk_text)
    
    token_count_counter = Counter()
    for text in texts:
        token_count_counter.update(pre_tokenize(text))
        
    return dict(token_count_counter)

def parse_docs(text_path: str, special_tokens: list[str]) -> dict[tuple[bytes,...], int]:
    """
    使用文件指针寻址和多进程，高吞吐、低内存开销地对文本进行预分词统计。
    在预分词前按特殊 token 分割，确保没有合并跨越特殊 token 边界。
    """
    num_cores = os.cpu_count() or 4
    # 划分成核心数 * 4 个块，以保障良好的任务动态分配和负载均衡
    desired_num_chunks = num_cores * 4
    
    # 取得作为切分边界的二进制特殊 token，通常使用第一个特殊 token (如 b"<|endoftext|>")
    split_special_token = special_tokens[0].encode("utf-8") if special_tokens else b"<|endoftext|>"
    
    with open(text_path, 'rb') as f:
        boundaries = find_chunk_boundaries(f, desired_num_chunks, split_special_token)
        
    tasks = [(boundaries[i], boundaries[i+1]) for i in range(len(boundaries) - 1)]
    
    globalCounter = Counter()
    with ProcessPoolExecutor(max_workers=num_cores) as executor:
        futures = [
            executor.submit(pre_tokenize_chunk_file, str(text_path), start, end, special_tokens)
            for start, end in tasks
        ]
        
        for future in futures:
            globalCounter.update(future.result())
            
    return dict(globalCounter)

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
        #top5 = sorted(pairs_frequency.items(), key=lambda x: (x[1], x[0]), reverse=True)[:5]
        #print(f"Round {len(merges) + 1} top pairs: {top5}")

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


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = dict(vocab)
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        self.merges = list(merges)
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.special_tokens = list(special_tokens) if special_tokens else []
        self.encode_cache: dict[bytes, tuple[int, ...]] = {}
        self.pretoken_pattern = re.compile(
            r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        )
        
        # 如果特殊 token 不在词表中，将其追加到词表末尾
        for token in self.special_tokens:
            token_bytes = token.encode("utf-8")
            if token_bytes not in self.reverse_vocab:
                new_id = len(self.vocab)
                while new_id in self.vocab:
                    new_id += 1
                self.vocab[new_id] = token_bytes
                self.reverse_vocab[token_bytes] = new_id

        # 编译用于分割特殊 token 的正则（按长度降序排序以保证最长匹配优先）
        if self.special_tokens:
            sorted_special = sorted(self.special_tokens, key=len, reverse=True)
            self.special_pattern = re.compile(
                "(" + "|".join(re.escape(t) for t in sorted_special) + ")"
            )
        else:
            self.special_pattern = None

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> Tokenizer:
        import json
        with open(vocab_filepath, encoding="utf-8") as f:
            raw_vocab = json.load(f)
        vocab = {int(k): v.encode("latin-1") for k, v in raw_vocab.items()}
        
        with open(merges_filepath, encoding="utf-8") as f:
            raw_merges = json.load(f)
        merges = [(m[0].encode("latin-1"), m[1].encode("latin-1")) for m in raw_merges]
        
        return cls(vocab, merges, special_tokens)

    def _encode_pretoken_bytes(self, pretoken_bytes: bytes) -> tuple[int, ...]:
        cached = self.encode_cache.get(pretoken_bytes)
        if cached is not None:
            return cached

        word = tuple(bytes([b]) for b in pretoken_bytes)

        while len(word) > 1:
            pairs = zip(word, word[1:])
            best_pair = min(
                pairs,
                key=lambda pair: self.merge_ranks.get(pair, float("inf")),
            )
            if best_pair not in self.merge_ranks:
                break

            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best_pair:
                    new_word.append(word[i] + word[i + 1])
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)

        token_ids = tuple(self.reverse_vocab[token_bytes] for token_bytes in word)
        self.encode_cache[pretoken_bytes] = token_ids
        return token_ids

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
            
        token_ids = []
        
        # 按特殊 token 分割文本
        if self.special_pattern:
            parts = self.special_pattern.split(text)
        else:
            parts = [text]
            
        for part in parts:
            if not part:
                continue
            if part in self.special_tokens:
                token_ids.append(self.reverse_vocab[part.encode("utf-8")])
            else:
                # 对非特殊 token 文本段进行正则预分词
                tokens = self.pretoken_pattern.finditer(part)
                for token in tokens:
                    token_ids.extend(self._encode_pretoken_bytes(token.group().encode("utf-8")))
                        
        return token_ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        # 逐行/逐段处理输入，保证 constant 内存占用
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        byte_list = []
        for token_id in ids:
            if token_id in self.vocab:
                byte_list.append(self.vocab[token_id])
        full_bytes = b"".join(byte_list)
        return full_bytes.decode("utf-8", errors="replace")
