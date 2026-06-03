import torch
import pickle
import os
import re
import sys
from src.model import make_model

sys.stdout.reconfigure(encoding='utf-8')

VOCAB_PATH = 'data/processed/vocab.pkl'
MODEL_PATH = 'models/best/model.pt'


def tokenize(text):
    text = str(text).lower()
    text = re.sub(r'([.,!?()])', r' \1 ', text)
    text = re.sub(r'\s{2,}', ' ', text)
    return text.strip().split()


def chat():
    if not os.path.exists(MODEL_PATH):
        print(f"Không tìm thấy model: {MODEL_PATH}")
        print("Hãy chạy train_gpu.py trước.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(VOCAB_PATH, 'rb') as f:
        vocab = pickle.load(f)
    word2idx = vocab['word2idx']
    idx2word = vocab['idx2word']

    ckpt  = torch.load(MODEL_PATH, map_location=device)
    model = make_model(
        len(word2idx),
        n_layer=ckpt['n_l'], d_model=ckpt['d_m'],
        n_head=ckpt['n_h'],  dropout=ckpt['dr']
    )
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"\n--- CHATBOT TOÁN RỜI RẠC | device={device} ---")
    print("Gõ 'exit' để thoát.\n")

    while True:
        try:
            user_input = input("Bạn: ").strip()
            if user_input.lower() in ['exit', 'quit', 'thoát']:
                break
            if not user_input:
                continue

            tokens = tokenize(user_input)
            prompt = (
                [word2idx['<sos>']]
                + [word2idx.get(w, word2idx['<unk>']) for w in tokens]
                + [word2idx['<sep>']]
            )
            x = torch.tensor([prompt]).to(device)

            with torch.no_grad():
                out_ids = model.generate(x, max_new_tokens=100, temperature=0.5, top_k=50)

            resp_ids    = out_ids[0][len(prompt):]
            resp_tokens = []
            for i in resp_ids:
                sym = idx2word[i.item()]
                if sym == '<eos>':
                    break
                if sym not in ['<pad>', '<sos>', '<unk>', '<sep>']:
                    resp_tokens.append(sym)

            response = " ".join(resp_tokens)
            response = re.sub(r'\s+([.,!?()])', r'\1', response).strip().rstrip('?')
            print(f"Bot: {response}\n")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Lỗi: {e}")


if __name__ == "__main__":
    chat()