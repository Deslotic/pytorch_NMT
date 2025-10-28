import jieba, re
jieba.setLogLevel('ERROR')

def zh_tokenize(text):
    return jieba.lcut(text)


def en_tokenize(text):
    pattern = r'\w+|[^\w\s]'
    return re.findall(pattern, text)


if __name__ == '__main__':
    zh_text = '天气真好。'
    print(zh_tokenize(zh_text))
    en_text = 'how do you do.'
    print(en_tokenize(en_text))