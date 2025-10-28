import torch, os
from torch import nn, Tensor
from torch.optim import AdamW
from torch.optim import lr_scheduler
from torch.cuda.amp import autocast, GradScaler
from torch.nn.utils.rnn import pad_sequence
from sacrebleu import corpus_bleu
from transformer import make_model
from utils import get_vocab, get_loader, en_tokenize
from cfg import *
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Translator:
    def __init__(self):
        self.vocabs = {k: v for k, v in zip(['en_id2vocab', 'en_vocab2id', 'zh_id2vocab', 'zh_vocab2id'], get_vocab())}
        self.model = make_model(device, len(self.vocabs['en_id2vocab']),
                                len(self.vocabs['zh_id2vocab']), MODELPARAMS.D_MODEL,
                                MODELPARAMS.D_FF, MODELPARAMS.NUM_BLOCKS, IDS.PAD,
                                MODELPARAMS.NUM_HEADS, MODELPARAMS.DROPOUT,
                                MODELPARAMS.MAX_LEN, True)
        if os.path.exists(PATHS.MODEL_BEST_PATH):
            self.model.load_state_dict(torch.load(PATHS.MODEL_BEST_PATH))

        self.loss_fn = nn.CrossEntropyLoss(ignore_index=IDS.PAD, label_smoothing=HYPERPARAMS.LABEL_SMOOTHING)
        self.opt = AdamW(self.model.parameters(), lr=HYPERPARAMS.LR, weight_decay=0)
        self.scheduler = self._get_scheduler(self.opt)
        # self.scaler = GradScaler()

    def train(self, kv_cache=False):
        train_loader = get_loader('train', HYPERPARAMS.BATCH_SIZE)
        val_loader = get_loader('val', HYPERPARAMS.BATCH_SIZE)
        best_bleu = 0
        counter = 0
        for epoch in range(1, HYPERPARAMS.EPOCHS + 1):
            self.model.train()
            train_loss = 0.
            for src_tensor, tgt_tensor, label_tensor, zh_text in train_loader:
                src_tensor, tgt_tensor, label_tensor = src_tensor.to(device), tgt_tensor.to(device), label_tensor.to(
                    device)
                # with autocast():
                pred = self.model.forward(src_tensor, tgt_tensor)
                loss = self.loss_fn(pred.reshape(-1, pred.shape[-1]), label_tensor.reshape(-1))

                # self.opt.zero_grad()
                # self.scaler.scale(loss).backward()
                # # 梯度裁剪防止梯度爆炸
                # self.scaler.unscale_(self.opt)
                # torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1)
                # self.scaler.step(self.opt)
                # self.scaler.update()

                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1)
                self.opt.step()

                train_loss += loss.item()
            self.scheduler.step()
            train_loss /= len(train_loader)

            # if epoch % 5 != 0:
            #     print(f'Epoch {epoch}, Train Loss: {train_loss:.4f}')
            #     continue

            self.model.eval()
            hyp, refs = [], []
            for src_tensor, _, _, zh_text in val_loader:
                src_tensor = src_tensor.to(device)
                hyp.extend(self.predict(src_tensor, kv_cache=kv_cache))
                refs.extend(zh_text)
            bleu = self.evaluate(hyp, refs)
            print(f'Epoch {epoch}, Train Loss: {train_loss:.4f}, BLEU: {bleu}')
            if bleu > best_bleu:
                best_bleu = bleu
                counter = 0
                torch.save(self.model.state_dict(), PATHS.MODEL_BEST_PATH)
            else:
                counter += 1
            if HYPERPARAMS.PATIENCE and counter >= HYPERPARAMS.PATIENCE:
                break
        torch.save(self.model.state_dict(), PATHS.MODEL_LAST_PATH)

        train_loader._iterator._shutdown_workers()
        val_loader._iterator._shutdown_workers()
        print(f'best bleu: {best_bleu}')

    def _sentence2tensor(self, sentences: list) -> Tensor:
        src = [
            torch.tensor(
                         [self.vocabs['en_vocab2id'].get(token, IDS.UNK) for token in en_tokenize(sentence.lower())]
                         )
            for sentence in sentences
        ]
        return pad_sequence(src, True, IDS.PAD).to(device)

    def predict(self, src, kv_cache=False):
        if not kv_cache:
            pred_tensor = torch.tensor([[IDS.SOS]] * src.shape[0], device=src.device)
            stop = torch.full((src.shape[0],), False, device=src.device)
            self.model.eval()
            with torch.no_grad():
                encoder_out, cross_mask = self.model.encoding(src)
                for _ in range(MODELPARAMS.MAX_LEN):
                    pred = self.model.predict(encoder_out, pred_tensor, cross_mask).argmax(-1, keepdim=True)
                    pred_tensor = torch.cat((pred_tensor, pred), dim=-1)
                    stop[torch.where(torch.eq(pred, IDS.EOS))[0]] = True
                    if stop.all():
                        break
            ret = []
            for token_list in pred_tensor.tolist():
                text = ''
                for token_idx in token_list:
                    if token_idx == IDS.SOS:
                        continue
                    if token_idx == IDS.EOS:
                        break
                    text += self.vocabs['zh_id2vocab'][token_idx]
                ret.append(text)
            return ret
        else:
            self.model.clr_cache()
            pred_tensors = []
            pred_tensor = torch.tensor([[IDS.SOS]] * src.shape[0], device=src.device)
            pred_tensors.append(pred_tensor)
            stop = torch.full((src.shape[0],), False, device=src.device)
            self.model.eval()
            with torch.no_grad():
                encoder_out, cross_mask = self.model.encoding(src)
                for _ in range(MODELPARAMS.MAX_LEN):
                    pred_tensor = self.model.predict_with_kv_cache(encoder_out, pred_tensor, cross_mask).argmax(-1, keepdim=False)
                    pred_tensors.append(pred_tensor)
                    stop[torch.where(torch.eq(pred_tensor, IDS.EOS))[0]] = True
                    if stop.all():
                        break
            ret = []
            for token_list in torch.cat(pred_tensors, -1).tolist():
                text = ''
                for token_idx in token_list:
                    if token_idx == IDS.SOS:
                        continue
                    if token_idx == IDS.EOS:
                        break
                    text += self.vocabs['zh_id2vocab'][token_idx]
                ret.append(text)
            return ret


    def translate(self, sentences: list, kv_cache=False):
        return self.predict(self._sentence2tensor(sentences), kv_cache=kv_cache)

    @staticmethod
    def evaluate(hyp, refs):
        bleu = corpus_bleu(hyp, [refs], tokenize='zh')
        return round(bleu.score, 2)

    @staticmethod
    def _get_scheduler(optimizer):
        warmup_scheduler = lr_scheduler.LinearLR(optimizer, 0.1, 1, HYPERPARAMS.EPOCHS // 10)
        cos_scheduler = lr_scheduler.CosineAnnealingLR(optimizer, HYPERPARAMS.EPOCHS - HYPERPARAMS.EPOCHS // 10, 1e-5)
        return lr_scheduler.SequentialLR(optimizer, [warmup_scheduler, cos_scheduler], [HYPERPARAMS.EPOCHS // 10])

    @staticmethod
    def _get_scheduler2(optimizer):
        def lr_lambda(step, warmup):
            if step <= warmup:
                lr = step / warmup * 10
            else:
                lr = warmup / step * 10
            return max(lr, 0.1)

        return lr_scheduler.LambdaLR(optimizer,
                                     lambda step: lr_lambda(step, HYPERPARAMS.EPOCHS // 4))


if __name__ == '__main__':
    translator = Translator()
    translator.train(True)
