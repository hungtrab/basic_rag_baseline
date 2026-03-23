# Progress — Baseline RAG Pipeline

## Status: ✅ HOÀN THÀNH — Pipeline chạy, RAGAS Faithfulness = 0.8039 ✅

---

## Bước 0 — Cập nhật docker-compose.yml
- [x] Thêm service `vllm` (Qwen2.5-1.5B-Instruct-AWQ, port 8001, mount từ slm-hosting)
- [x] Thêm service `rag-api` (FastAPI, port 8000, depends_on qdrant + jina + vllm)
- [x] Thêm volumes (qdrant_data)
- [x] Health check cho tất cả services

## Bước 1 — Dockerfile
- [x] Tạo `docker/Dockerfile` (python:3.11-slim, copy src/ + config/)

## Bước 2 — Config & Models
- [x] `.env.example` (QDRANT_URL, EMBEDDING_URL, VLLM_URL, VLLM_MODEL, COLLECTION_NAME)
- [x] `config/settings.yaml` (chunk_size=512, overlap=50, top_k=5, threshold=0.3)
- [x] `config/prompts.yaml` (system + user template, output JSON format)
- [x] `src/core/config.py` (load env + yaml)
- [x] `src/core/models.py` (IngestRequest/Response, QueryRequest/Response, HealthResponse)

## Bước 3 — Ingestion
- [x] `src/ingestion/parser.py` (pymupdf4llm: PDF → Markdown)
- [x] `src/ingestion/chunker.py` (RecursiveCharacterTextSplitter, 512/50)
- [x] `src/ingestion/embedder.py` (HTTP POST đến Infinity Server, batch embedding)

## Bước 4 — Vector Store
- [x] `src/retrieval/vector_store.py` (init_collection, upsert_chunks, search với threshold)

## Bước 5 — Generation
- [x] `src/generation/prompt_builder.py` (load YAML, fill context + query)
- [x] `src/generation/llm_client.py` (AsyncOpenAI → vLLM /v1/chat/completions, parse JSON response)

## Bước 6 — FastAPI
- [x] `src/api/main.py` (lifespan: init_collection, include router)
- [x] `src/api/routes.py` (GET /health, POST /ingest, POST /query)

## Bước 7 — Scripts
- [x] `scripts/ingest.py` (scan data/ dir, ingest tất cả PDF)
- [x] `scripts/evaluate.py` (load dataset.json, chạy pipeline, RAGAS, lưu results/)

## Bước 8 — RAGAS
- [x] `eval/dataset.json` (template 2 câu — cần thêm 18 câu thực tế từ tài liệu)
- [x] `src/evaluation/ragas_eval.py` (Faithfulness + Answer Relevancy)

## Bước 9 — requirements.txt & .env.example
- [x] `requirements.txt`
- [x] `.env.example`

---

## Bước 10 — Dữ liệu mock (data/)

- [x] Tạo 20 PDF tiếng Anh (`doc01.pdf` – `doc20.pdf`) bằng LaTeX
  - Lịch sử (Rome, Mongol, Industrial Revolution, WWII ~9 trang)
  - Địa lý (Đông Nam Á, Trung Á, châu Phi)
  - Nội bộ fake (TechCorp, DataSys, MegaCorp ~12 trang)
  - Mật fake (Operation Horizon, Project Phoenix, Project Delta)
  - Research paper (Transformer NLP, Vector DB RAG, LLM Quantization)
- [x] Tạo 20 PDF tiếng Việt (`vn01.pdf` – `vn20.pdf`) bằng LaTeX
  - Lịch sử (Bắc thuộc, nhà Lý, nhà Trần, chiến tranh 1955–1975, toàn cảnh ~8 trang)
  - Địa lý (Trường Sơn/Tây Nguyên, ĐBSCL, biển đảo Việt Nam)
  - Nội bộ fake (TechViet Q3, FintechVN rủi ro, DataTech roadmap, MegaViet ~9 trang)
  - Mật fake (Dự án Rồng Xanh, Chiến dịch Phượng Hoàng, báo cáo lỗ hổng bảo mật)
  - Research paper (ASR tiếng Việt, ViRAG, lượng tử hóa LLM)
- [x] Source `.tex` lưu tại `data/latex_src/` (40 file)
- [x] Tổng cộng: **40 PDF** — đủ đa dạng để test RAG pipeline

---

## Việc còn lại (cần làm thủ công)

- [x] Copy file `.env.example` → `.env`
- [x] Đặt PDF tài liệu vào thư mục `data/` ← **40 PDF mock (20 EN + 20 VN)**
- [x] Build và chạy: `docker compose up -d` ← Tất cả services healthy
- [x] Ingest: `docker compose exec rag-api python scripts/ingest.py` ← 1023 vectors
- [x] Test query: `POST /query` ← Trả lời đúng cả tiếng Việt lẫn tiếng Anh
- [x] Điền 20 cặp Q&A thực tế vào `eval/dataset.json`
- [x] Chạy RAGAS: Faithfulness = **0.8039** ✅ (target > 0.7)

---

## Log

| Thời gian | Bước | Kết quả |
|---|---|---|
| 2026-03-15 | Bước 0–9 | Tạo toàn bộ code baseline |
| 2026-03-15 | Refactor LLM | Thay Ollama → vLLM từ slm-hosting (OpenAI-compatible API, model Qwen2.5-1.5B-Instruct-AWQ) |
| 2026-03-15 | Fix bug | Embedder URL `/embeddings` → `/v1/embeddings` (Infinity Server OpenAI-compatible) |
| 2026-03-15 | Fix build | Pin langchain==0.3.17 + langchain-core==0.3.28 vào requirements.txt để tránh pip backtrack |
| 2026-03-15 | Docker build | ✅ Image `basic-rag:test` build thành công (exit 0) |
| 2026-03-15 | Mock data | Tạo 20 PDF tiếng Anh (doc01–doc20) bằng LaTeX, compile thành công |
| 2026-03-15 | Mock data VN | Tạo 20 PDF tiếng Việt (vn01–vn20) bằng LaTeX với T5 encoding, compile thành công |
| 2026-03-16 | Fix deps | Pin langchain-core==0.3.33, langchain-text-splitters==0.3.3, openai==1.58.1, langchain-openai==0.2.14 |
| 2026-03-16 | Fix Jina | Chuyển Jina v3 → BGE-M3 (engine torch --device cpu) vì flash_attn cần CUDA |
| 2026-03-16 | Fix healthcheck | Qdrant dùng bash /dev/tcp thay curl/wget (không có trong image) |
| 2026-03-16 | Fix embedder | URL /v1/embeddings → /embeddings (Infinity v0.0.77 không có /v1 prefix) |
| 2026-03-16 | Ingest | ✅ 40 PDF → 1023 vectors trong Qdrant |
| 2026-03-16 | RAGAS eval | ✅ Faithfulness = 0.8039 (20 câu hỏi, judge = Qwen2.5-1.5B via vLLM) |
