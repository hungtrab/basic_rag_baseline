# Kế Hoạch Baseline RAG Pipeline

## Mục tiêu
Xây dựng hệ thống RAG baseline theo yêu cầu:
- **Vector search** (Dense Cosine, Qdrant)
- **Recursive chunking** (512 tokens, overlap 50)
- **1 embedding model** (Jina v3 via Infinity Server — đã có trong docker-compose)
- **LLM generation** (vLLM từ Week 1 — tái sử dụng `slm-hosting`, model `Qwen2.5-1.5B-Instruct-AWQ`)
- **FastAPI** với 3 endpoints: `POST /ingest`, `POST /query`, `GET /health`
- **RAGAS** đánh giá: Faithfulness + Answer Relevancy

---

## Tổng quan hệ thống

```
deploy_w2/
├── slm-hosting/          ← Week 1: vLLM + model (TÁI SỬ DỤNG)
│   └── models/Qwen2.5-1.5B-Instruct-AWQ/
└── basic_rag/            ← Week 2: RAG pipeline (project này)
    ├── docker/
    ├── src/
    ├── config/
    └── ...
```

**Luồng dữ liệu:**
```
PDF → parse → chunk → embed (Jina v3) → Qdrant
Query → embed → search Qdrant → build prompt → vLLM → answer + sources
```

---

## Cấu trúc thư mục

```
basic_rag/
├── docker/
│   ├── docker-compose.yml     # ✅ Hoàn thành
│   └── Dockerfile             # ✅ Hoàn thành
├── src/
│   ├── core/
│   │   ├── config.py          # ✅ Load env + yaml
│   │   └── models.py          # ✅ Pydantic schemas
│   ├── ingestion/
│   │   ├── parser.py          # ✅ PyMuPDF4LLM: PDF → Markdown
│   │   ├── chunker.py         # ✅ RecursiveCharacterTextSplitter
│   │   └── embedder.py        # ✅ Gọi Infinity Server (Jina v3)
│   ├── retrieval/
│   │   └── vector_store.py    # ✅ Qdrant: upsert + search
│   ├── generation/
│   │   ├── prompt_builder.py  # ✅ Load YAML template + fill context
│   │   └── llm_client.py      # ✅ Gọi vLLM (OpenAI-compatible API)
│   ├── evaluation/
│   │   └── ragas_eval.py      # ✅ Faithfulness + Answer Relevancy
│   └── api/
│       ├── main.py            # ✅ FastAPI app + lifespan
│       └── routes.py          # ✅ /ingest, /query, /health
├── config/
│   ├── settings.yaml          # ✅ chunk_size=512, overlap=50, top_k=5
│   └── prompts.yaml           # ✅ System + user prompt (output JSON)
├── data/                      # ← Đặt PDF tài liệu vào đây
├── eval/
│   ├── dataset.json           # ✅ Template — cần điền 20 cặp Q&A thực
│   └── results/               # Kết quả RAGAS sau khi chạy
├── scripts/
│   ├── ingest.py              # ✅ Scan data/, ingest tất cả PDF
│   └── evaluate.py            # ✅ Chạy RAGAS, lưu results/
├── requirements.txt           # ✅
├── .env.example               # ✅
└── README.md                  # TODO
```

---

## Các services trong docker-compose

| Service | Image | Port | Vai trò |
|---|---|---|---|
| `qdrant` | `qdrant/qdrant:v1.12.0` | 6333 | Vector database |
| `jina-embedding` | `michaelf34/infinity:0.0.77` | 18081 | Embedding (Jina v3, GPU) |
| `vllm` | `vllm/vllm-openai:v0.6.6.post1` | 8001 (host) | LLM generation (GPU, mount model từ slm-hosting) |
| `redis` | `redis:7-alpine` | 6379 | Cache (tùy chọn) |
| `rag-api` | build local | 8000 | FastAPI RAG pipeline |

**Lưu ý:** `vllm` mount model từ `../../slm-hosting/models` — không download lại, tái sử dụng từ Week 1.

---

## Biến môi trường (.env)

```env
QDRANT_URL=http://qdrant:6333
EMBEDDING_URL=http://jina-embedding:18081
VLLM_URL=http://vllm:8000
VLLM_MODEL=/models/Qwen2.5-1.5B-Instruct-AWQ
COLLECTION_NAME=rag_docs
```

---

## Chi tiết từng thành phần

### Ingestion Pipeline
- **Parser:** `pymupdf4llm` — PDF → Markdown (0.12s/doc, nhanh, không OCR)
- **Chunker:** `RecursiveCharacterTextSplitter` — 512 tokens, overlap 50, separator `[\n\n, \n, ., " "]`
- **Embedder:** HTTP POST đến Infinity Server → Jina v3 (dim=1024, hỗ trợ tiếng Việt)

### Retrieval
- **Vector search:** Cosine similarity, threshold=0.3 (dưới ngưỡng → tự động từ chối)
- **Top-k:** 5 chunks

### Generation
- **Prompt:** Load từ `config/prompts.yaml` — không hardcode
- **LLM:** vLLM qua OpenAI-compatible API (`AsyncOpenAI` + `base_url=http://vllm:8000/v1`)
- **Model:** `Qwen2.5-1.5B-Instruct-AWQ` (AWQ 4-bit, GPU)
- **Output:** JSON `{"answer": "...", "sources": [...]}`

### Evaluation
- **RAGAS metrics:** Faithfulness + Answer Relevancy
- **Dataset:** 20 cặp `(question, ground_truth)` trong `eval/dataset.json`
- **Target:** Faithfulness > 0.7, Answer Relevancy > 0.7

---

## Trạng thái hiện tại

### ✅ Đã hoàn thành (code)
- Toàn bộ cấu trúc thư mục và code
- docker-compose với 5 services (kể cả vLLM)
- Dockerfile cho rag-api
- Config, models, ingestion, retrieval, generation, evaluation, API
- Scripts CLI (ingest + evaluate)

### 🔲 Còn lại (thực thi)
1. `cp .env.example .env`
2. Đặt PDF vào `data/`
3. `cd docker && docker-compose up --build`
4. Ingest: `POST /ingest` hoặc `python scripts/ingest.py`
5. Test: `POST /query`
6. Điền 20 Q&A vào `eval/dataset.json`
7. `python scripts/evaluate.py` → kiểm tra RAGAS scores
8. Viết `README.md`

---

## Kiểm tra hoàn thành Baseline

- [ ] `docker-compose up --build` → tất cả 5 container healthy
- [ ] `GET /health` → `{"status": "ok", "services": {"qdrant": "ok", "embedding": "ok", "vllm": "ok"}}`
- [ ] `POST /ingest {"file_path": "/app/data/xxx.pdf"}` → `{"chunks_stored": N}`
- [ ] `POST /query {"query": "..."}` → `{"answer": "...", "sources": [...]}`
- [ ] RAGAS: Faithfulness > 0.7, Answer Relevancy > 0.7
