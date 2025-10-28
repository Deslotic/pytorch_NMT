import json
from typing import Literal
import torch
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
from .tokenizer import *
from .vocab import get_vocab
from cfg import *

class NewsDataset(Dataset):
    def __init__(self, flag: Literal['train', 'val', 'test']='train',len=500,  **kwargs):
        paths = PATHS.DATA_PATHS
        path = paths[flag]
        with open(path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        _, self.en_vocab, _, self.zh_vocab = get_vocab(**kwargs)
        self.len = len
        pass


    def __len__(self):
        return min(len(self.data), self.len)

    def __getitem__(self, idx):
        en_text, zh_text = self.data[idx]
        en_idxs = [self.en_vocab.get(token.lower(), IDS.UNK) for token in en_tokenize(en_text)]
        zh_idxs = [self.zh_vocab.get(token.lower(), IDS.UNK) for token in zh_tokenize(zh_text)]
        return en_idxs, zh_idxs, zh_text


def collate_fn(batch):
    en_idxs, zh_idxs, zh_text = zip(*batch)
    src_tensor = pad_sequence([torch.LongTensor(en_idx) for en_idx in en_idxs], True, IDS.PAD)
    tgt_tensor = pad_sequence([torch.LongTensor([IDS.SOS] + zh_idx) for zh_idx in zh_idxs], True, IDS.PAD)
    label_tensor = pad_sequence([torch.LongTensor(zh_idx + [IDS.EOS]) for zh_idx in zh_idxs], True, IDS.PAD)
    return src_tensor, tgt_tensor, label_tensor, zh_text

def get_loader(flag: Literal['train', 'val', 'test']='train', batch_size=128):
    return DataLoader(NewsDataset(flag),
                      batch_size=batch_size,
                      shuffle=True if flag == 'train' else False,
                      collate_fn=collate_fn,
                      num_workers=8,
                      pin_memory=True,
                      persistent_workers=True)

if __name__ == '__main__':
    loader = get_loader('train', 128)
    en_max, zh_max = 0, 0
    for src_tensor, tgt_tensor, label_tensor, zh_text in loader:
        en_max = max(en_max, src_tensor.shape[1])
        zh_max = max(zh_max, tgt_tensor.shape[1])
        print(en_max, zh_max)