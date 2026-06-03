import torch
import pickle
import os
import re
import sys
import time
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

VOCAB_PATH = 'data/processed/vocab.pkl'
MODEL_PATH = 'models/best/model.pt'

model     = None
word2idx  = None
idx2word  = None
device    = None
model_info = {}


def tokenize(text):
    text = str(text).lower()
    text = re.sub(r'([.,!?()])', r' \1 ', text)
    text = re.sub(r'\s{2,}', ' ', text)
    return text.strip().split()


def load_model():
    global model, word2idx, idx2word, device, model_info

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
    from model import make_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(VOCAB_PATH):
        print(f"[WARN] Không tìm thấy vocab: {VOCAB_PATH}")
        return False
    if not os.path.exists(MODEL_PATH):
        print(f"[WARN] Không tìm thấy model: {MODEL_PATH}")
        return False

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

    model_info = {
        "vocab_size": len(word2idx),
        "d_model":    ckpt['d_m'],
        "n_layers":   ckpt['n_l'],
        "n_heads":    ckpt['n_h'],
        "device":     str(device),
    }
    print(f"[OK] Model loaded on {device} | d_model={ckpt['d_m']} | layers={ckpt['n_l']}")
    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    success = load_model()
    if not success:
        print("[WARN] Server khởi động KHÔNG có model. Chat API sẽ trả về 503.")
    yield


app = FastAPI(
    title="Transformer Chatbot - Toán Rời Rạc",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HistoryItem(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: Optional[List[HistoryItem]] = None
    temperature: float = 0.3
    top_k: int = 3
    max_tokens: int = 100


class ChatResponse(BaseModel):
    response: str
    tokens_generated: int
    inference_time_ms: float


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "model_loaded": model is not None, "model_info": model_info}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model chưa được load.")

    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Tin nhắn không được để trống.")

    start = time.perf_counter()

    msg_lower = message.lower()
    if len(msg_lower) < 25:
        if any(w in msg_lower for w in ["chào", "hello", "hi ", "xin chào", "alo"]):
            return ChatResponse(
                response="Chào bạn! 👋 Mình là Trợ lý AI môn Toán Rời Rạc. Bạn cần hỏi gì nào?",
                tokens_generated=0,
                inference_time_ms=1.0,
            )
        if any(w in msg_lower for w in ["cảm ơn", "thank", "cám ơn", "tks"]):
            return ChatResponse(
                response="Không có gì! 😊 Chúc bạn học tốt môn Toán Rời Rạc nhé!",
                tokens_generated=0,
                inference_time_ms=1.0,
            )

    tokens = tokenize(message)
    if not tokens:
        raise HTTPException(status_code=400, detail="Không tokenize được tin nhắn.")

    prompt = (
        [word2idx['<sos>']]
        + [word2idx.get(w, word2idx['<unk>']) for w in tokens]
        + [word2idx['<sep>']]
    )
    x = torch.tensor([prompt]).to(device)

    with torch.no_grad():
        out_ids = model.generate(x, max_new_tokens=req.max_tokens,
                                 temperature=req.temperature, top_k=req.top_k)

    elapsed_ms = (time.perf_counter() - start) * 1000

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

    if not response:
        response = "Mình chưa học tới phần này. Bạn hỏi câu khác nhé!"

    return ChatResponse(
        response=response,
        tokens_generated=len(resp_tokens),
        inference_time_ms=round(elapsed_ms, 2),
    )


web_dir = os.path.join(os.path.dirname(__file__), "web")
if os.path.isdir(web_dir):
    app.mount("/assets", StaticFiles(directory=os.path.join(web_dir, "assets")), name="assets")

    @app.get("/")
    async def serve_frontend():
        return FileResponse(os.path.join(web_dir, "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
