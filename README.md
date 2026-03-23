# Baseline RAG Pipeline — Week 2 Challenge 1

Hệ thống RAG production-grade: **Jina v3** (embedding) + **Qdrant** (vector DB) + **vLLM/Qwen2.5** (generation).

## Kiến trúc

```
PDF ──► PyMuPDF4LLM ──► Chunker (512/50) ──► Jina v3 ──► Qdrant
                                                              │
Query ──► Jina v3 ──► Qdrant search ──► Prompt ──► vLLM ──► Answer + Sources
```

## Tech Stack

| Component | Công nghệ | Lý do chọn |
|---|---|---|
| Document Parser | PyMuPDF4LLM | Nhanh nhất (0.12s/doc), output Markdown |
| Chunker | RecursiveCharacterTextSplitter | Baseline tốt nhất, 512/50 tokens |
| Embedding | Jina v3 (Infinity Server) | MTEB 65.5, hỗ trợ tiếng Việt tốt, miễn phí |
| Vector DB | Qdrant v1.12 | Production-ready, cosine similarity, fast |
| LLM | vLLM + Qwen2.5-1.5B-Instruct-AWQ | Tái sử dụng từ Week 1, OpenAI-compatible API |
| API | FastAPI | Async, auto docs tại /docs |

## Cài đặt

### Yêu cầu
- Docker + Docker Compose
- NVIDIA GPU + nvidia-container-toolkit
- Model đã có tại `../slm-hosting/models/Qwen2.5-1.5B-Instruct-AWQ`

### 1. Chuẩn bị

```bash
# Copy cấu hình
cp .env.example .env

# Đặt PDF vào thư mục data/
cp /path/to/your/documents/*.pdf data/
```

### 2. Khởi động services

```bash
cd docker
docker compose up --build -d

# Kiểm tra tất cả container healthy
docker compose ps
```

Chờ ~2 phút để vLLM và Jina load model.

### 3. Ingest tài liệu

```bash
# Ingest từng file qua API
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"file_path": "/app/data/your_document.pdf"}'

# Hoặc ingest toàn bộ thư mục data/ qua script
docker compose exec rag-api python scripts/ingest.py --data-dir /app/data
```

### 4. Truy vấn

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "câu hỏi của bạn"}'
```

Response:
```json
{
  "answer": "Câu trả lời dựa trên tài liệu...",
  "sources": ["document.pdf:12", "document.pdf:15"],
  "query": "câu hỏi của bạn"
}
```

## API Endpoints

| Method | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/health` | Kiểm tra trạng thái tất cả services |
| `POST` | `/ingest` | Ingest một file PDF |
| `POST` | `/query` | Truy vấn RAG pipeline |
| `GET` | `/docs` | Swagger UI tự động |

## Đánh giá RAGAS

```bash
# 1. Điền câu hỏi + ground truth vào eval/dataset.json (20 cặp)
# 2. Chạy evaluation
python scripts/evaluate.py --dataset eval/dataset.json

# Kết quả lưu tại eval/results/eval_YYYYMMDD_HHMMSS.json
```

**Target:** Faithfulness > 0.7 | Answer Relevancy > 0.7

## Kết quả RAGAS

| Metric | Score | Target | Status |
|---|---|---|---|
| Faithfulness | **0.8039** | > 0.7 | ✅ Đạt |
| Answer Relevancy | N/A* | > 0.7 | — |

*\* Answer Relevancy cần embedding judge — Infinity v0.0.77 không có `/v1/embeddings`. Dùng faithfulness-only với vLLM Qwen2.5-1.5B làm judge.*

*(Chạy ngày 2026-03-16, 20 câu hỏi: 10 tiếng Việt + 10 tiếng Anh)*
