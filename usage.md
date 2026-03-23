# Usage Guide — Baseline RAG Pipeline

## Trạng thái hiện tại

| Service | Trạng thái | Ghi chú |
|---|---|---|
| vLLM (slm-hosting) | ✅ Running | Internal network, không expose ra host |
| Qdrant | ❌ Chưa start | Cần `docker compose up` |
| Jina Embedding | ❌ Chưa start | Cần `docker compose up` |
| RAG API | ❌ Chưa start | Cần `docker compose up` |

> **Lưu ý GPU conflict**: vLLM từ slm-hosting và vLLM trong RAG compose đều dùng GPU 0.
> Chọn một trong hai phương án bên dưới.

---

## Phương án A — Dùng vLLM của RAG compose (khuyến nghị nếu slm-hosting không cần)

### 1. Dừng vLLM slm-hosting (giải phóng GPU)

```bash
cd /home/hungchan/Work/deploy_w2/slm-hosting/docker
docker compose stop vllm
```

### 2. Khởi động RAG stack

```bash
cd /home/hungchan/Work/deploy_w2/basic_rag/docker
docker compose up -d

# Kiểm tra tất cả healthy (~3 phút chờ Jina + vLLM load model)
watch docker compose ps
```

---

## Phương án B — Tái sử dụng vLLM slm-hosting (không conflict GPU)

Chỉnh `.env` để trỏ ra host:

```bash
# Tìm IP của container vllm-qwen trong mạng của nó
docker inspect vllm-qwen | grep '"IPAddress"'

# Hoặc dùng host.docker.internal nếu rag-api dùng host network
# Cách đơn giản nhất: expose vllm-qwen ra host port
```

Sửa `docker/docker-compose.yml` — thêm port cho vllm (hoặc bỏ vllm service ra):

```yaml
# Trong slm-hosting compose, thêm port expose:
vllm:
  ports:
    - "8001:8000"
```

Rồi sửa `.env` của basic_rag:

```bash
VLLM_URL=http://host.docker.internal:8001
```

Và trong `basic_rag/docker/docker-compose.yml`, bỏ/comment service `vllm` đi.

---

## Quick Test (sau khi services up)

### Health check

```bash
curl http://localhost:8000/health | python3 -m json.tool
```

Expected:
```json
{
  "status": "ok",
  "services": {
    "qdrant": "ok",
    "embedding": "ok",
    "vllm": "ok"
  }
}
```

### Ingest 1 file PDF

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"file_path": "/app/data/vn01.pdf"}'
```

### Query nhanh

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Hai Bà Trưng là ai?"}' | python3 -m json.tool
```

---

## Full Test — Ingest toàn bộ 40 PDF

```bash
# Chạy script ingest bên trong container
docker compose exec rag-api python scripts/ingest.py --data-dir /app/data

# Theo dõi tiến trình (terminal khác)
docker compose logs -f rag-api
```

Kết quả mong đợi: ~40 dòng `✅ Ingested: doc01.pdf (N chunks)` — mất khoảng 3–5 phút.

---

## Test Query sau khi ingest

```bash
# Tiếng Việt
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Chiến thắng Bạch Đằng năm 938 do ai lãnh đạo?"}' | python3 -m json.tool

# Tiếng Anh
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What were the main causes of World War II?"}' | python3 -m json.tool

# Query với top_k tùy chỉnh
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Lý Thường Kiệt", "top_k": 3}' | python3 -m json.tool
```

---

## RAGAS Evaluation

### Yêu cầu

RAGAS cần LLM judge (mặc định dùng OpenAI API). Có 3 lựa chọn:

**Option 1 — OpenAI API** (chính xác nhất):
```bash
export OPENAI_API_KEY="sk-..."
```

**Option 2 — Dùng vLLM local làm judge** (free, cần cấu hình thêm):
```python
# Trong src/evaluation/ragas_eval.py, thêm:
from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI

judge_llm = ChatOpenAI(
    base_url="http://localhost:8001/v1",
    api_key="not-needed",
    model="/models/Qwen2.5-1.5B-Instruct-AWQ"
)
```

**Option 3 — Skip RAGAS**, chỉ xem answer thủ công.

### Chạy RAGAS full (20 câu hỏi)

```bash
# Từ thư mục basic_rag/
python scripts/evaluate.py --dataset eval/dataset.json

# Hoặc bên trong container
docker compose exec rag-api python scripts/evaluate.py \
  --dataset /app/eval/dataset.json
```

Kết quả lưu tại `eval/results/eval_YYYYMMDD_HHMMSS.json`:
```json
{
  "faithfulness": 0.75,
  "answer_relevancy": 0.82,
  "num_samples": 20,
  "timestamp": "2026-03-15T..."
}
```

**Target:** Faithfulness > 0.7 | Answer Relevancy > 0.7

---

## Troubleshooting

| Triệu chứng | Nguyên nhân | Fix |
|---|---|---|
| `embedding: unreachable` | Jina chưa load xong | Đợi thêm 2 phút, check `docker compose logs jina-embedding` |
| `vllm: unreachable` | GPU conflict / model chưa load | `docker compose logs vllm` |
| `500` trên `/ingest` | File path sai | Path phải là trong container: `/app/data/...` |
| Answer = "Không tìm thấy" | Chưa ingest | Chạy ingest script trước |
| RAGAS timeout | vLLM judge quá chậm | Tăng timeout hoặc dùng OpenAI API |

```bash
# Xem log real-time
docker compose logs -f rag-api

# Restart 1 service
docker compose restart rag-api

# Xóa Qdrant collection và ingest lại từ đầu
curl -X DELETE http://localhost:6333/collections/rag_docs
```

---

## Swagger UI

```
http://localhost:8000/docs
```
