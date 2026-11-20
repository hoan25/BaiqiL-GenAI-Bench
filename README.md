# PromptAlign AI

Hệ thống đánh giá mức độ khớp giữa prompt văn bản và ảnh được tạo bởi AI (GenAI-Bench).  
Mô hình dùng **CLIP** (frozen) trích xuất embedding, sau đó huấn luyện đầu hồi quy **Ridge / MLP** trên tập GenAI-Bench 9.598 cặp để dự đoán điểm khớp 1–5.

---

## Cấu trúc thư mục

```
BTL/
├── code/                    # Toàn bộ mã nguồn
│   ├── src/                 # Thư viện Python chính
│   │   ├── data/            # Đọc dữ liệu, QA, manifest, split, validate
│   │   ├── models/          # CLIP encoder, regression head, interaction features
│   │   ├── training/        # Huấn luyện, trích xuất embedding, synthetic negatives
│   │   ├── inference/       # Predictor, ensemble predictor
│   │   └── evaluation/      # Baselines, metrics (MAE/RMSE/Spearman/pairwise)
│   ├── backend/             # FastAPI backend (REST API)
│   │   └── app/             # main.py, services.py, limits.py
│   ├── frontend/            # React (Vite) frontend
│   │   └── src/main.jsx     # Giao diện upload ảnh, chấm điểm, so sánh, dashboard
│   ├── scripts/             # Script tiện ích (tải model, trích xuất, training, QA...)
│   ├── tests/               # Kiểm thử unit và integration
│   ├── notebooks/           # Notebook Kaggle/local (G0–G3)
│   ├── configs/             # Cấu hình mô hình và holdout
│   └── requirements*.txt    # Dependencies theo môi trường
├── data/                    # Dữ liệu ảnh/prompt/nhãn (không upload ảnh nặng)
│   ├── external20/          # 20 ảnh + ratings + samples (tập đánh giá ngoài)
│   ├── development40/       # 40 cặp phát triển + form chấm điểm
│   └── image_eval_dataset_v2_20_anh/  # Bộ 20 ảnh v2 + ratings template
├── project_records/         # Hồ sơ dự án
│   ├── PROJECT_PLAN.md      # Kế hoạch gốc
│   ├── TEST_PLAN.md         # Kế hoạch kiểm thử
│   ├── docs/                # PROGRESS.md, SCORING_AND_TRAINING.md, WEB_LOCAL.md...
│   ├── reports/             # Báo cáo kết quả thực nghiệm, ảnh chụp màn hình
│   └── result/              # Tổng hợp kết quả bàn giao
├── .gitignore
├── AGENTS.md                # Quy trình tiếp tục cho AI agent
└── README.md
```

> **Lưu ý:** Thư mục `.cache/` (checkpoint CLIP, embeddings), `.venv/`, `.venv-repro/`, `node_modules/` và các file `.pt`/`.zip`/`.npz` nặng **không được commit** lên Git.

---

## Kiến trúc mô hình

```
Ảnh + Prompt  ──►  CLIP ViT-B/32 (frozen)  ──►  [text_emb | image_emb] (512+512)
                                                           │
                                                   Ridge / MLP head
                                                           │
                                                   Điểm khớp [1–5]
```

- **Encoder:** `openai/clip-vit-base-patch32` chạy offline (không cần internet khi inference)
- **Head:** Ridge Regression hoặc MLP (1 hidden layer, 64 neurons, sigmoid output) — chọn seed42 MLP theo validation MAE
- **Training:** 9.598 cặp GenAI-Bench (Kaggle T4 trích embedding, CPU local fit head)
- **Validation MAE (seed42):** `0.7738` | Holdout MAE: `0.7919` | Holdout Spearman: `0.437`

---

## Kết quả đánh giá

| Tập | Mô hình | MAE | RMSE | Spearman | Pairwise Acc. |
|-----|---------|-----|------|----------|---------------|
| Validation GenAI-Bench | MLP seed42 | 0.774 | 0.952 | 0.449 | 0.670 |
| Holdout GenAI-Bench | MLP seed42 | 0.792 | 0.967 | 0.437 | 0.670 |
| External 20 ảnh | MLP seed42 | 1.457 | 1.623 | -0.308 | — |
| External 20 ảnh | Ensemble 25% synthetic | 1.146 | — | 0.321 | 3/3 ordering |

> Nhãn **external20** do người dùng chấm tay; nhãn **v2** là AI-simulated (không dùng nghiệm thu độc lập).

---

## Cài đặt và chạy

### Yêu cầu
- Python 3.13 (CPython, Windows x64)
- Node.js 24+
- CLIP model tải về local (xem `code/scripts/download_clip.py`)

### Cài đặt môi trường Python

```powershell
# Tạo venv (từ thư mục BTL)
py -3.13 -m venv .venv
.venv\Scripts\python.exe -X utf8 -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -X utf8 -m pip install -r code/requirements-api.txt
```

### Chạy Backend API

```powershell
# Từ thư mục BTL
$env:PROMPTALIGN_CLIP = '.cache/models/clip-vit-base-patch32/<hash>'
$env:PROMPTALIGN_TRAINING = '.cache/reviewed-training-20261020T174855207187Z/training-seed42'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
cd code
../.venv/Scripts/python.exe -X utf8 -m uvicorn backend.app.main:configured_app --factory --host 127.0.0.1 --port 8000
```

API endpoint chính:
- `GET  /api/health` — kiểm tra trạng thái mô hình
- `POST /api/evaluate` — chấm điểm 1 ảnh với 1 prompt
- `POST /api/compare` — so sánh thứ hạng 2–6 ảnh
- `GET  /api/metrics` — xem metrics validation

### Chạy Frontend

```powershell
# Terminal khác, từ thư mục BTL
cd code/frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

Mở trình duyệt: `http://127.0.0.1:5173`

### Chạy kiểm thử

```powershell
# Từ thư mục code/
../.venv/Scripts/python.exe -X utf8 -m pytest tests -q
```

---

## Quy trình dữ liệu và huấn luyện

```
Kaggle Dataset (GenAI-Bench)
        │
        ▼
  scripts/kaggle_data.py     ← Tải, xác thực, chuẩn bị parquet
        │
        ▼
  scripts/extract_embeddings.py  ← CLIP encode → .npz (Kaggle T4)
        │
        ▼
  scripts/train_regression.py    ← Fit Ridge/MLP trên embedding (CPU)
        │
        ▼
  .cache/training-seed42/        ← Checkpoint + result.json + checksum
        │
        ▼
  backend/app/main.py            ← FastAPI serve inference
```

---

## Tài liệu tham khảo

- [PROJECT_PLAN.md](project_records/PROJECT_PLAN.md) — kế hoạch và gate G0–G7
- [TEST_PLAN.md](project_records/TEST_PLAN.md) — kế hoạch kiểm thử chi tiết
- [PROGRESS.md](project_records/docs/PROGRESS.md) — nhật ký tiến độ đầy đủ
- [SCORING_AND_TRAINING.md](project_records/docs/SCORING_AND_TRAINING.md) — rubric chấm điểm và lịch sử training
- [WEB_LOCAL.md](project_records/docs/WEB_LOCAL.md) — hướng dẫn chạy web local và rollback
- [REORGANIZATION.md](project_records/REORGANIZATION.md) — cấu trúc thư mục và đường dẫn

---

## Trạng thái hiện tại

| Mốc | Trạng thái |
|-----|-----------|
| G0 — Bootstrap, môi trường, CI Kaggle | ✅ PASS (local + Kaggle) |
| G1 — QA dữ liệu full 9.598 cặp | ✅ PASS |
| G2 — Trích xuất embedding CLIP | ✅ PASS |
| G3 — Huấn luyện Ridge/MLP, chọn model | ✅ PASS (MLP seed42) |
| G4 — Backend HTTP + acceptance tests | ✅ PASS |
| G5 — Frontend E2E browser tests | ✅ PASS |
| G6 — Optional extensions | ⬜ NOT RUN |
| G7 — Holdout, external eval, UAT/release | 🔄 IN PROGRESS |
