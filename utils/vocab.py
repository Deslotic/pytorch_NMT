import os, json, numpy as np
from collections import Counter
from .tokenizer import zh_tokenize, en_tokenize
from cfg import *


def get_vocab(save_paths:list=None, limit=-1, thresh=0)->list:
    if save_paths is None:
        save_paths = PATHS.SAVE_PATHS
    bool_array = np.asarray([os.path.exists(path) for path in save_paths])
    if bool_array.all():
        vocabs = []
        for path in save_paths:
            with open(path, 'r', encoding='utf-8') as f:
                vocabs.append(json.load(f))
        return vocabs

    load_path = PATHS.TRAIN_PATH

    en_id2vocab = ['<pad>', '<unk>', '<sos>', '<eos>']
    zh_id2vocab = ['<pad>', '<unk>', '<sos>', '<eos>']

    en_list, zh_list = [], []
    with open(load_path, 'r', encoding='utf-8') as f:
        data = json.load(f) if limit < 0 else json.load(f)[:limit]
    for en_text, zh_text in data:
        en_list += en_tokenize(en_text.lower())
        zh_list += zh_tokenize(zh_text.lower())
    en_count = Counter(en_list).most_common()
    zh_count = Counter(zh_list).most_common()
    en_id2vocab += [k for k,v in en_count if v > thresh]
    zh_id2vocab += [k for k,v in zh_count if v > thresh]
    en_vocab2id = {x: i for i, x in enumerate(en_id2vocab)}
    zh_vocab2id = {x: i for i, x in enumerate(zh_id2vocab)}
    vocabs = [en_id2vocab, en_vocab2id, zh_id2vocab, zh_vocab2id]

    for path, vocab in zip(save_paths, vocabs):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(vocab, f)
    return vocabs


if __name__ == '__main__':
    get_vocab()