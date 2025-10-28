class IDS:
    PAD = 0
    UNK = 1
    SOS = 2
    EOS = 3


class PATHS:
    DATA_PATHS = {
        'train': r'data\train.json',
        'test': r'',
        'val': r'val.json'
    }
    TRAIN_PATH = DATA_PATHS['train']
    TEST_PATH = DATA_PATHS['test']
    VAL_PATH = DATA_PATHS['val']
    SAVE_PATHS = [r'data\en_id2vocab.json',
                  r'data\en_vocab2id.json',
                  r'data\zh_id2vocab.json',
                  r'data\zh_vocab2id.json']
    MODEL_BEST_PATH = r'models\best.pt'
    MODEL_LAST_PATH = r'models\last.pt'


class HYPERPARAMS:
    EPOCHS = 1000
    BATCH_SIZE = 128
    LABEL_SMOOTHING = 0.1
    LR = 0.0001
    PATIENCE = 0


class MODELPARAMS:
    D_MODEL = 512
    D_FF = 2048
    NUM_HEADS = 8
    NUM_BLOCKS = 8
    DROPOUT = 0.1
    MAX_LEN = 20

