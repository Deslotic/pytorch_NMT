from translator import Translator
import json
from sacrebleu import corpus_bleu


if __name__ == '__main__':
    with open('data/train.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    src = [en for en, zh in data]
    refs = [[zh for en, zh in data]]
    translator = Translator()
    hyp = translator.translate(src)
    for sentence in hyp:
        print(sentence)
    bleu = corpus_bleu(hyp, refs, tokenize='zh')
    print(bleu.score)