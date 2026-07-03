from collections.abc import Iterable
from collections.abc import Iterator
from pathlib import Path
import pickle
import regex as re


BYTES_TOKENS = tuple(bytes([i]) for i in range(256))
GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class Tokenizer:

    def __init__(self,vocab:dict[int, bytes], merges:list[tuple[bytes, bytes]], special_tokens: list[str] | None = None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens if special_tokens is not None else []
        self.inv_vocab = {v: k for k, v in vocab.items()}


    @classmethod
    def from_files(cls, vocab_filepath:str, merges_filepath: str, special_tokens:list[str] | None = None):
        # 1.首先验证文件地址是否存在
        vocab_path = Path(vocab_filepath)
        merges_path = Path(merges_filepath)

        if not vocab_path.exists():
            raise FileNotFoundError(f"找不到词表文件: {vocab_filepath}")
        if not merges_path.exists():
            raise FileNotFoundError(f"找不到合并规则文件: {merges_filepath}")


        # 2.从文件路径去读文件, 将文件内容转换为init方法的输入格式
        if vocab_path.suffix == '.pkl':
            vocab, merges = load_pickle(vocab_path, merges_path)
        elif vocab_path.suffix == '.txt':
            vocab, merges = parse_txt(vocab_path, merges_path)
        elif vocab_path.suffix == '.json':
            vocab, merges = parse_json(vocab_path, merges_path)
        else:
            raise ValueError("不支持的文件格式！")
        
        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)
    
    def _encode_pretoken(self, pretoken: str) -> list[int]:
        byte_lst = word_to_byte_list(pretoken)
        word_pair_counts = self.pairs_in_word(byte_lst)
        while len(byte_lst) >= 2:
            result = next((item for item in self.merges if item in word_pair_counts),None)
            if not result :
                break
            byte_lst = self.apply_merge(byte_lst, result)
            word_pair_counts = self.pairs_in_word(byte_lst)
        return [self.inv_vocab[byte] for byte in byte_lst]


    def encode(self,text:str) -> list[int]:
        if not text:
            return []
        # 处理特殊字符
        fixed_text = self.deal_special_tokens(text)
        word_lst = []
        # 正则表达式，以符号为分隔切割文本，分成单字节
        # 根据训练得到的词表与合并记录进行合并
        compiled_pat = re.compile(GPT2_PAT)
        for segment in fixed_text:
            if segment in self.special_tokens:
                token_bytes = segment.encode('utf-8')
                special_id = self.inv_vocab.get(token_bytes)
                if special_id is not None:
                    word_lst.append(special_id)
                    continue
            for match in compiled_pat.finditer(segment):
                ids = self._encode_pretoken(match.group(0))
                word_lst.extend(ids)
        return word_lst
    
    def encode_iterable(self, iterable:Iterable[str]) -> Iterator[int]:
        compiled_pat = re.compile(GPT2_PAT)
        for text in iterable:
            fixed_text = self.deal_special_tokens(text)
            for segment in fixed_text:
                if segment in self.special_tokens:
                    token_bytes = segment.encode('utf-8')
                    special_id = self.inv_vocab.get(token_bytes)
                    if special_id is not None:
                        yield special_id
                    continue
                for match in compiled_pat.finditer(segment):
                    ids = self._encode_pretoken(match.group(0))
                    # 用 yield from 把列表里的 ID 一个一个地荡出去
                    yield from ids

    def decode(self, ids:list[int]) -> str:
        word_tuple = [self.vocab[id] for id in ids]
        full_bytes = b"".join(word_tuple)
        text = full_bytes.decode(encoding='utf-8', errors='replace')
        return text

    def apply_merge(self,byte_lst:list, result:tuple) -> list:
        first , second  = result
        i = 0
        new_word = []

        while i < len(byte_lst):
            if i < len(byte_lst) - 1 and byte_lst[i] == first and byte_lst[i+1] == second:
                new_word.append(first+second)
                i += 2
            else:
                new_word.append(byte_lst[i])
                i += 1
        return new_word

    def deal_special_tokens(self,text:str) -> list:
        special_tokens = self.special_tokens
        if special_tokens:
            escaped_tokens = [re.escape(tok) for tok in special_tokens]
            # pattern = "|".join(sorted(escaped_tokens, key = len, reverse = True))
            pattern = f"({"|".join(sorted(escaped_tokens, key=len, reverse=True))})"
            segments = [seg for seg in re.split(pattern, text) if seg]
        else:
            segments = [text]
        return segments
    
    def pairs_in_word(self,word:list[bytes]) -> set[tuple[bytes,bytes]]:
        if len(word) < 2:
            return set()
        return set(zip(word,word[1:]))



def word_to_byte_list(token: str):
    """将字符串先用 utf-8编码成数字串再转化为字节"""
    encoded = token.encode("utf-8")
    return list(BYTES_TOKENS[b] for b in encoded)

def load_pickle(vocab_filepath:str, merges_filepath: str):
    with open(vocab_filepath, 'rb') as f:  
        vocab = pickle.load(f)
    with open(merges_filepath, 'rb') as f:
        merges = pickle.load(f)
    return vocab, merges

def parse_txt(vocab_filepath:str, merges_filepath: str):
    pass

def parse_json(vocab_filepath:str, merges_filepath: str):  
    pass
