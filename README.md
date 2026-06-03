# 🤖 Transformer Chatbot – Toán Rời Rạc

Chatbot AI tự huấn luyện từ đầu, chuyên giải đáp câu hỏi môn **Toán Rời Rạc**. Mô hình sử dụng kiến trúc **Transformer Decoder-only** được xây dựng bằng PyTorch thuần.

---

## 📂 Cấu trúc thư mục

```
Transformer-chatbox/
├── data/
│   ├── raw/               ← output.csv (dữ liệu gốc)
│   ├── augmented/         ← augmented.csv (tự tạo)
│   └── processed/         ← data.pkl, vocab.pkl (tự tạo)
├── models/
│   ├── all/               ← model_small.pt, model_medium.pt, model_large.pt
│   └── best/              ← model.pt (model tốt nhất, dùng cho Web)
├── logs/                  ← log training, biểu đồ
├── src/
│   ├── model.py           ← Kiến trúc Transformer
│   ├── augment_data.py    ← Tăng cường dữ liệu
│   ├── preprocess.py      ← Tokenize & tạo vocab
│   ├── train_gpu.py       ← Huấn luyện trên GPU
│   ├── train.py           ← Huấn luyện trên CPU
│   └── plot_history.py    ← Vẽ biểu đồ loss/accuracy
├── web/                   ← Giao diện web (phục vụ bởi api.py)
├── api.py                 ← Backend FastAPI
├── chat.py                ← Chat trực tiếp qua terminal
└── requirements.txt
```

---

## ⚙️ Thông số các mô hình

| Cấu hình | D_Model | Layers | Heads | Batch | Epochs | LR   |
|:---------|:-------:|:------:|:-----:|:-----:|:------:|:----:|
| small    | 256     | 4      | 8     | 64    | 200    | 5e-4 |
| medium   | 512     | 6      | 8     | 32    | 300    | 3e-4 |
| large    | 768     | 12     | 12    | 8     | 500    | 1e-4 |

Model **large** yêu cầu ~4GB VRAM. Nếu OOM, giảm `BATCH_SIZE` xuống `4` trong `MODEL_CONFIGS["large"]`.

---

## 🛠 Hướng dẫn cài đặt & chạy

### Bước 1 – Cài PyTorch có GPU

Kiểm tra CUDA version:
```powershell
nvidia-smi
```

Cài PyTorch (chọn đúng CUDA version của máy):

```powershell
# CUDA 12.4 / 12.5
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CPU only
pip install torch torchvision torchaudio
```

Kiểm tra PyTorch nhận GPU:
```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Bước 2 – Cài thư viện còn lại

```powershell
pip install -r requirements.txt
```

### Bước 3 – Chuẩn bị dữ liệu

Tải file dữ liệu: [Google Drive](https://drive.google.com/drive/folders/17U5mYwNusa2OKSnUFA4fyNiI6aPK1_vd?usp=sharing)  
Đặt vào: `data/raw/output.csv`  
*(Định dạng: `topic,question,answer` hoặc phân cách bằng `;`)*

```powershell
python src/augment_data.py   # tạo data/augmented/augmented.csv
python src/preprocess.py     # tạo data/processed/data.pkl + vocab.pkl
```

### Bước 4 – Huấn luyện

```powershell
# GPU (khuyên dùng) – train cả 3 mô hình, tự chọn best
python src/train_gpu.py

# CPU only
python src/train.py
```

Sau khi train xong:
- `models/all/` chứa 3 file: `model_small.pt`, `model_medium.pt`, `model_large.pt`
- `models/best/model.pt` là model tốt nhất (tự động copy)

### Bước 5 – Chạy Web

```powershell
pip install fastapi uvicorn
python api.py
```

Mở trình duyệt: [http://localhost:8000](http://localhost:8000)

### Hoặc chat qua terminal

```powershell
python chat.py
```

---

## ⚠️ Lưu ý

- File `output.csv` cần đúng 3 cột: `topic`, `question`, `answer`.
- Nếu OOM trên GPU: giảm `BATCH_SIZE` trong `MODEL_CONFIGS["large"]` → thử `4`.
- Model được lưu theo val_loss thấp nhất (best checkpoint).
