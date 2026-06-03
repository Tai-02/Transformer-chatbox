import pandas as pd
import re
import pickle
import os
import sys
from collections import Counter
from sklearn.model_selection import train_test_split

sys.stdout.reconfigure(encoding='utf-8')

INPUT_CSV  = 'data/augmented/augmented.csv'
DATA_DIR   = 'data/processed'
VOCAB_PATH = os.path.join(DATA_DIR, 'vocab.pkl')
DATA_PATH  = os.path.join(DATA_DIR, 'data.pkl')

os.makedirs(DATA_DIR, exist_ok=True)


def tokenize(text):
    text = str(text).lower()
    text = re.sub(r'([.,!?()])', r' \1 ', text)
    text = re.sub(r'\s{2,}', ' ', text)
    return text.strip().split()


def build_vocab(sentences, min_freq=1):
    counter = Counter()
    for s in sentences:
        counter.update(s)
    special = ['<pad>', '<sos>', '<eos>', '<unk>', '<sep>']
    words = [w for w, f in counter.items() if f >= min_freq and w not in special]
    vocab = special + words
    w2i = {w: i for i, w in enumerate(vocab)}
    i2w = {i: w for i, w in enumerate(vocab)}
    return w2i, i2w


def encode(df, word2idx):
    seqs = []
    for _, row in df.iterrows():
        q = tokenize(row['question'])
        a = tokenize(row['answer'])
        q_idx = [word2idx.get(w, word2idx['<unk>']) for w in q]
        a_idx = [word2idx.get(w, word2idx['<unk>']) for w in a]
        seqs.append(
            [word2idx['<sos>']] + q_idx + [word2idx['<sep>']] + a_idx + [word2idx['<eos>']]
        )
    return seqs


def main():
    if not os.path.exists(INPUT_CSV):
        print(f"Không tìm thấy {INPUT_CSV}. Hãy chạy augment_data.py trước.")
        return

    df = pd.read_csv(INPUT_CSV, sep=';', header=None,
                     names=['topic', 'question', 'answer'],
                     encoding='utf-8-sig').dropna(subset=['question', 'answer'])

    print(f"Tổng mẫu: {len(df)}")

    all_text = []
    for _, row in df.iterrows():
        all_text.append(tokenize(row['question']))
        all_text.append(tokenize(row['answer']))

    word2idx, idx2word = build_vocab(all_text)
    with open(VOCAB_PATH, 'wb') as f:
        pickle.dump({'word2idx': word2idx, 'idx2word': idx2word}, f)
    print(f"Vocab size: {len(word2idx)}")

    train_df, val_df = train_test_split(
        df, test_size=0.15, stratify=df['topic'], random_state=42
    )
    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)

    train_seqs = encode(train_df, word2idx)
    val_seqs   = encode(val_df, word2idx)

    with open(DATA_PATH, 'wb') as f:
        pickle.dump({
            'sequences': train_seqs + val_seqs,
            'topics':    train_df['topic'].tolist() + val_df['topic'].tolist(),
            'train': {'sequences': train_seqs, 'topics': train_df['topic'].tolist()},
            'val':   {'sequences': val_seqs,   'topics': val_df['topic'].tolist()},
        }, f)

    print(f"Train: {len(train_seqs)} | Val: {len(val_seqs)}")
    print(f"Đã lưu: {DATA_PATH} và {VOCAB_PATH}")


if __name__ == "__main__":
    main()