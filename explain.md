# Giải Thích Chi Tiết: Baseline RAG Pipeline

## Pipeline Tổng Quan

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                         BASELINE RAG PIPELINE                               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  ┌─────────────────────────────────────────────────────────────────────┐    ║
║  │  OFFLINE — INGESTION                                                 │    ║
║  │                                                                      │    ║
║  │  PDF files                                                           │    ║
║  │     │                                                                │    ║
║  │     ▼  PyMuPDF4LLM (0.12s/doc)                                      │    ║
║  │  Markdown text                                                       │    ║
║  │     │                                                                │    ║
║  │     ▼  RecursiveCharacterTextSplitter (chunk_size=512, overlap=50)  │    ║
║  │  Chunks [ {text, source, chunk_index}, ... ]                        │    ║
║  │     │                                                                │    ║
║  │     ▼  BGE-M3 via Infinity Server (CPU, port 18081)                 │    ║
║  │  Embeddings [ [f32 × 1024], ... ]                                   │    ║
║  │     │                                                                │    ║
║  │     ▼  Qdrant upsert (cosine, dim=1024)                             │    ║
║  │  Vector Store ✓  (1023 vectors từ 40 PDF)                           │    ║
║  └─────────────────────────────────────────────────────────────────────┘    ║
║                                                                              ║
║  ┌─────────────────────────────────────────────────────────────────────┐    ║
║  │  ONLINE — QUERY                                                      │    ║
║  │                                                                      │    ║
║  │  User query  ──►  Streamlit UI (port 8501)                          │    ║
║  │                        │                                            │    ║
║  │                        ▼  POST /query                               │    ║
║  │                   FastAPI (port 8000)                               │    ║
║  │                        │                                            │    ║
║  │             ┌──────────┴───────────┐                                │    ║
║  │             ▼                      ▼                                │    ║
║  │   BGE-M3 embed query        ─────────────                           │    ║
║  │   [f32 × 1024]              │  Qdrant   │  search top-K             │    ║
║  │             │               │  cosine   │  score ≥ 0.3              │    ║
║  │             └──────────────►│  search   │                           │    ║
║  │                             ─────────────                           │    ║
║  │                                  │                                  │    ║
║  │                                  ▼  top-5 chunks + scores           │    ║
║  │                          prompt_builder.py                          │    ║
║  │                          [system_msg, user_msg(context+query)]      │    ║
║  │                                  │                                  │    ║
║  │                                  ▼  POST /v1/chat/completions       │    ║
║  │                   vLLM: Qwen2.5-1.5B-Instruct-AWQ (GPU)            │    ║
║  │                                  │                                  │    ║
║  │                                  ▼  JSON parse                      │    ║
║  │               { "answer": "...", "sources": [...] }                 │    ║
║  │                                  │                                  │    ║
║  │                                  ▼                                  │    ║
║  │                   Response + Contexts → UI                          │    ║
║  └─────────────────────────────────────────────────────────────────────┘    ║
║                                                                              ║
║  ┌─────────────────────────────────────────────────────────────────────┐    ║
║  │  EVALUATION — RAGAS                                                  │    ║
║  │                                                                      │    ║
║  │  dataset.json (20 Q&A)                                               │    ║
║  │     │                                                                │    ║
║  │     ▼  chạy query pipeline cho từng câu                             │    ║
║  │  { question, answer, contexts, ground_truth }                       │    ║
║  │     │                                                                │    ║
║  │     ▼  RAGAS evaluate()  judge = Qwen2.5-1.5B via vLLM             │    ║
║  │                                                                      │    ║
║  │  Faithfulness:     0.8039  ✅  (target > 0.7)                       │    ║
║  │  Answer Relevancy: N/A         (Infinity v0.0.77 no /v1/embeddings) │    ║
║  └─────────────────────────────────────────────────────────────────────┘    ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

---

## Services và cổng kết nối

```
┌─────────────────────────────────────────────────────────────┐
│  Docker Compose Network: basic_rag                          │
│                                                             │
│  ┌──────────────┐    :6333   ┌─────────────────────────┐   │
│  │   rag-api    │ ──────────►│   Qdrant v1.12.0        │   │
│  │  (FastAPI)   │            │   Vector DB             │   │
│  │  port 8000   │            └─────────────────────────┘   │
│  │              │    :18081  ┌─────────────────────────┐   │
│  │              │ ──────────►│   Infinity v0.0.77      │   │
│  │              │            │   BGE-M3 (CPU/ONNX)     │   │
│  │              │            └─────────────────────────┘   │
│  │              │    :8000   ┌─────────────────────────┐   │
│  │              │ ──────────►│   vLLM v0.6.6           │   │
│  │              │            │   Qwen2.5-1.5B-AWQ(GPU) │   │
│  └──────────────┘            └─────────────────────────┘   │
│         ▲                                                    │
│         │ :8000                                             │
└─────────┼───────────────────────────────────────────────────┘
          │
  ┌───────┴──────┐
  │  Streamlit   │  (host, port 8501)
  │  Chat UI     │
  └──────────────┘
          ▲
          │ browser
       User
```

---

## Bước 0 — Hạ tầng: docker-compose.yml

**Mục tiêu:** Khởi động các services, đảm bảo `rag-api` chỉ start sau khi phụ thuộc healthy.

```yaml
# docker/docker-compose.yml (phiên bản thực tế đã deploy)

services:
  # 1. Qdrant — vector database
  qdrant:
    image: qdrant/qdrant:v1.12.0
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage
    healthcheck:
      # ⚠️ Qdrant image không có curl hay wget!
      # Dùng bash /dev/tcp để HTTP request thủ công
      test: ["CMD", "bash", "-c",
             "exec 3<>/dev/tcp/localhost/6333 && echo -e 'GET /readyz HTTP/1.0\\r\\n\\r\\n' >&3 && grep -q 'ready' <&3"]
      interval: 30s
      timeout: 10s
      retries: 5

  # 2. Embedding Server — BGE-M3 qua Infinity (CPU mode)
  jina-embedding:
    image: michaelf34/infinity:0.0.77
    environment:
      - CUDA_VISIBLE_DEVICES=""    # tắt GPU, chạy CPU để nhường GPU cho vLLM
    command: v2 --model-id BAAI/bge-m3 --batch-size 16 --port 18081 --engine torch --device cpu
    #         ⚠️ engine=optimum bị treo với model này, phải dùng torch --device cpu
    ports:
      - "18081:18081"
    volumes:
      - ./hf_cache:/app/.cache
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:18081/health"]
      start_period: 120s           # BGE-M3 cần ~2 phút load lên CPU

  # 3. vLLM — LLM server (chiếm toàn bộ GPU)
  vllm:
    container_name: vllm-qwen
    image: vllm/vllm-openai:v0.6.6.post1
    runtime: nvidia
    ports:
      - "8001:8000"
    volumes:
      - ../../slm-hosting/models:/models   # model có sẵn từ Week 1
    command: >
      --model /models/Qwen2.5-1.5B-Instruct-AWQ
      --quantization awq
      --dtype half
      --gpu-memory-utilization 0.90        # tăng lên 0.90 vì BGE-M3 đã dùng CPU
      --max-model-len 2048
      --max-num-seqs 8
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      start_period: 120s

  # 4. RAG API
  rag-api:
    build:
      context: ..
      dockerfile: docker/Dockerfile
    ports:
      - "8000:8000"
    env_file: ../.env
    volumes:
      - ../data:/app/data
      - ../eval:/app/eval
      - ../config:/app/config     # mount config để thay đổi không cần rebuild
    depends_on:
      qdrant:         { condition: service_healthy }
      jina-embedding: { condition: service_healthy }
      vllm:           { condition: service_healthy }

volumes:
  qdrant_data:
```

**Tại sao BGE-M3 thay vì Jina v3?**
Jina v3 dùng custom model code import `flash_attn` ở module level — `flash_attn` gọi `torch.cuda.init()` ngay lúc import, dù có set `CUDA_VISIBLE_DEVICES=""`. Kết quả: container crash với `RuntimeError: Found no NVIDIA driver`. BGE-M3 là standard HuggingFace model, không có dependency này.

**Tại sao `bash /dev/tcp` cho Qdrant healthcheck?**
Qdrant v1.12.0 image không cài curl hay wget. `/dev/tcp` là bash built-in — tạo TCP socket, gửi HTTP request thủ công, đọc response để kiểm tra.

---

## Bước 1 — Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements TRƯỚC source code để tận dụng Docker layer cache.
# Nếu requirements.txt không đổi, Docker skip bước pip install khi rebuild.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY config/ ./config/
COPY scripts/ ./scripts/

EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**requirements.txt** (phiên bản pin thực tế đã test):
```
fastapi==0.115.0
openai==1.58.1               # phải ≥1.58.1 cho langchain-openai==0.2.14
uvicorn==0.30.6
pymupdf4llm==0.0.17
langchain-text-splitters==0.3.3   # phải ≥0.3.3 cho langchain==0.3.17
langchain-core==0.3.33            # phải ≥0.3.33 cho langchain==0.3.17
langchain==0.3.17
langchain-openai==0.2.14     # dùng cho RAGAS judge
qdrant-client==1.12.0
httpx==0.27.0
pyyaml==6.0.2
pydantic-settings==2.5.2
ragas==0.2.6
datasets==3.1.0
```

---

## Bước 2 — Config & Models

### config/settings.yaml
```yaml
ingestion:
  chunk_size: 512
  chunk_overlap: 50
  embedding_dim: 1024         # BGE-M3 output dim
  embedding_model: BAAI/bge-m3

retrieval:
  top_k: 5
  similarity_threshold: 0.3

generation:
  max_tokens: 512             # ⚠️ Qwen2.5-1.5B chỉ có 2048 context window
  temperature: 0.1            # giảm từ 1024 để tránh overflow khi context dài
```

### src/core/models.py
```python
class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    query: str
    contexts: Optional[List[str]] = None   # trả về chunks để UI hiển thị
```

---

## Bước 3 — Ingestion Pipeline

### Luồng ingestion chi tiết

```
PDF file
  │
  ▼  pymupdf4llm.to_markdown()
  │
  │  Input:  /app/data/vn01.pdf  (5 trang)
  │  Output: "# Thời kỳ Bắc thuộc\n\nNăm 111 TCN..."
  │
  ▼  RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)
  │
  │  Separators (theo thứ tự ưu tiên): ["\n\n", "\n", ".", " ", ""]
  │  → thử cắt tại paragraph trước, rồi dòng, rồi câu
  │
  │  Output: 24 chunks, mỗi chunk tối đa 512 ký tự
  │  [{"text": "Năm 111 TCN...", "metadata": {"source": "vn01.pdf", "chunk_index": 0}}, ...]
  │
  ▼  POST http://jina-embedding:18081/embeddings
  │  body: {"input": ["chunk1", "chunk2", ...], "model": "BAAI/bge-m3"}
  │
  │  ⚠️ Infinity v0.0.77: endpoint là /embeddings (KHÔNG phải /v1/embeddings)
  │  Trả về: {"data": [{"index": 0, "embedding": [f32 × 1024]}, ...]}
  │  Sort by index để đảm bảo embeddings[i] ↔ chunks[i]
  │
  ▼  Qdrant upsert
     PointStruct(
       id = uuid4(),
       vector = [f32 × 1024],
       payload = {"text": "...", "source": "vn01.pdf", "chunk_index": 0}
     )
```

### 3a. parser.py
```python
import pymupdf4llm

def parse_pdf(file_path: str) -> str:
    md_text = pymupdf4llm.to_markdown(str(path))
    return md_text
```

**Tại sao `pymupdf4llm`?** Nhanh nhất (0.12s/doc), output Markdown giữ heading/table.

### 3b. chunker.py
```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50,
    separators=["\n\n", "\n", ".", " ", ""],
)
```

**Tại sao overlap 50?** Câu trả lời đôi khi nằm ở ranh giới 2 chunk liên tiếp. Overlap đảm bảo thông tin không mất ở đường cắt.

### 3c. embedder.py
```python
async def embed_texts(texts: List[str]) -> List[List[float]]:
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{EMBEDDING_URL}/embeddings",          # ⚠️ không có /v1/ prefix
            json={"input": texts, "model": "BAAI/bge-m3"},
        )
        data = response.json()
        embeddings = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in embeddings]
```

---

## Bước 4 — Vector Store: Qdrant

### Kiến trúc lưu trữ
```
Qdrant Collection "rag_docs"
├── config: size=1024, distance=Cosine
└── points:
    ├── Point { id: uuid, vector: [f32×1024], payload: {text, source, chunk_index} }
    ├── Point { id: uuid, vector: [f32×1024], payload: {text, source, chunk_index} }
    └── ... (1023 points từ 40 PDF)
```

```python
def init_collection():
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
    )

def search(query_embedding, top_k=5) -> List[Dict]:
    results = client.query_points(          # qdrant-client >= 1.7 dùng query_points
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k,
        score_threshold=0.3,
    )
    return [{"text": r.payload["text"], "source": ..., "score": r.score} for r in results.points]
```

**Tại sao `score_threshold=0.3`?** Cosine score < 0.3 nghĩa là query và chunk gần như không liên quan. Tốt hơn là trả "không tìm thấy" thay vì hallucinate từ context vô nghĩa.

---

## Bước 5 — Generation

### Luồng generation chi tiết
```
query: "Hai Bà Trưng là ai?"
  │
  ▼  embed_query() → [f32 × 1024]
  │
  ▼  Qdrant search (cosine, top-5, threshold=0.3)
  │
  │  contexts = [
  │    {"text": "Cuộc khởi nghĩa Hai Bà Trưng...", "source": "vn01.pdf", "score": 0.82},
  │    {"text": "Trưng Trắc và Trưng Nhị...",       "source": "vn01.pdf", "score": 0.79},
  │    ...
  │  ]
  │
  ▼  build_messages() → format prompt
  │
  │  system: "Chỉ trả lời dựa trên CONTEXT. Output JSON..."
  │  user:   "[1] (Nguồn: vn01.pdf, chunk 4)\nCuộc khởi nghĩa...\n\nCÂU HỎI: Hai Bà Trưng là ai?"
  │
  ▼  POST http://vllm:8000/v1/chat/completions
  │  model: /models/Qwen2.5-1.5B-Instruct-AWQ
  │  max_tokens: 512  (⚠️ giới hạn 2048 context window)
  │
  ▼  parse JSON response
     {"answer": "Hai Bà Trưng là Trưng Trắc và Trưng Nhị...", "sources": ["vn01.pdf, chunk 4"]}
```

### prompt_builder.py
```python
def build_messages(query: str, contexts: List[Dict]) -> List[Dict]:
    prompts = yaml.safe_load(open("config/prompts.yaml"))
    context_text = "\n\n".join(
        f"[{i+1}] (Nguồn: {c['source']}, chunk {c['chunk_index']})\n{c['text']}"
        for i, c in enumerate(contexts)
    )
    user_content = prompts["user"].format(context=context_text, query=query)
    return [
        {"role": "system", "content": prompts["system"]},
        {"role": "user",   "content": user_content},
    ]
```

### llm_client.py
```python
from openai import AsyncOpenAI

async def generate(messages) -> Tuple[str, List[str]]:
    client = AsyncOpenAI(
        base_url=f"{VLLM_URL}/v1",
        api_key="not-needed",
        http_client=httpx.AsyncClient(timeout=60.0),
    )
    response = await client.chat.completions.create(
        model=VLLM_MODEL,
        messages=messages,
        max_tokens=MAX_TOKENS,    # 512 — tránh overflow context 2048
        temperature=TEMPERATURE,  # 0.1 — sát context, ít sáng tạo
    )
    raw = response.choices[0].message.content
    try:
        parsed = json.loads(raw)
        return parsed.get("answer", raw), parsed.get("sources", [])
    except json.JSONDecodeError:
        return raw, []
```

---

## Bước 6 — FastAPI

### Luồng request /query
```
POST /query {"query": "...", "top_k": 5}
        │
        ▼  FastAPI routes.py
        │
   ┌────┴──────────────────────────────────────────────────────┐
   │                                                           │
   ▼ async                                                     ▼ sync
embed_query(req.query)                                   (chờ embedding)
[BGE-M3 via HTTP]                                              │
        │                                                      │
        └──────────────────►  search(embedding, top_k)         │
                             [Qdrant cosine search]            │
                                      │                        │
                                      ▼                        │
                             build_messages(query, contexts)   │
                                      │                        │
                                      ▼ async                  │
                             generate(messages)                │
                             [vLLM via AsyncOpenAI]            │
                                      │                        │
                                      ▼                        │
                             QueryResponse(                     │
                               answer=...,                     │
                               sources=[...],                  │
                               contexts=[...],   ← mới thêm   │
                             )                                 │
   └───────────────────────────────────────────────────────────┘
```

### routes.py
```python
@router.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    query_embedding = await embed_query(req.query)
    contexts = search(query_embedding, top_k=req.top_k)

    if not contexts:
        return QueryResponse(answer="Tôi không tìm thấy thông tin này trong tài liệu.",
                             sources=[], query=req.query, contexts=[])

    messages = build_messages(req.query, contexts)
    answer, sources = await generate(messages)

    if not sources:
        sources = [f"{c['source']}:{c['chunk_index']}" for c in contexts]

    return QueryResponse(
        answer=answer,
        sources=sources,
        query=req.query,
        contexts=[c["text"] for c in contexts],   # trả về raw chunks cho UI
    )
```

---

## Bước 7 — Streamlit UI (`ui/app.py`)

### Kiến trúc UI
```
Browser (port 8501)
        │
        ▼
Streamlit app.py (host, RAG_API_URL=http://localhost:8000)
        │
        ├── Sidebar
        │     ├── Top-K slider (1–10)
        │     ├── Toggle: hiện sources / contexts
        │     ├── Health check button → GET /health
        │     └── Quick suggestions (8 câu mẫu)
        │
        └── Main area
              ├── Chat history (session_state)
              ├── Chat input → POST /query
              └── Response:
                    ├── answer (markdown)
                    ├── 📎 Sources (expander)
                    └── 📄 Chunks nội dung (expander, toggle)
```

```python
# Gọi RAG API
resp = requests.post(
    f"{RAG_API_URL}/query",
    json={"query": query, "top_k": top_k},
    timeout=60,
)
data = resp.json()
answer   = data["answer"]
sources  = data.get("sources", [])
contexts = data.get("contexts", [])   # raw chunks để debug

st.markdown(answer)
with st.expander("📎 Nguồn tài liệu"):
    for src in sources:
        st.code(src)
with st.expander("📄 Nội dung chunks"):
    for ctx in contexts:
        st.text(ctx[:500])
```

---

## Bước 8 — RAGAS Evaluation

### Dataset: 20 câu hỏi thực tế
```
eval/dataset.json
├── 10 câu tiếng Việt (vn01–vn18):
│     Lịch sử (Hai Bà Trưng, Bạch Đằng, nhà Lý, nhà Trần, Tết Mậu Thân)
│     Địa lý (Fansipan)
│     Nội bộ fake (TechViet Q3 doanh thu)
│     Research paper (ViSpeech-MT F1, ViRAG, LLM quantization)
│
└── 10 câu tiếng Anh (doc05–doc19):
      Lịch sử (Julius Caesar, WWII, Mongol Empire, Industrial Revolution)
      Công nghệ (AWQ vs GPTQ, Transformer attention, HNSW indexing)
      Nội bộ fake (TechCorp security audit, Operation Horizon)
      Địa lý (Sahara Desert)
```

### Cấu hình RAGAS với vLLM judge
```python
from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI

# Dùng vLLM local làm LLM judge (không cần OpenAI API key)
judge_llm = LangchainLLMWrapper(ChatOpenAI(
    base_url=f"{vllm_url}/v1",
    api_key="not-needed",
    model=vllm_model,
    temperature=0,
    max_tokens=512,
))
faithfulness.llm = judge_llm

# Truncate contexts để tránh overflow context window 2048
ragas_data = {
    "contexts": [[c[:400] for c in r["contexts"][:3]] for r in results],
    ...
}
score = evaluate(ds, metrics=[faithfulness])
```

**Tại sao chỉ Faithfulness, không có Answer Relevancy?**
Answer Relevancy cần embedding judge để so sánh "câu hỏi được tạo ra từ answer" với câu hỏi gốc. Infinity v0.0.77 expose endpoint `/embeddings` nhưng OpenAI SDK gọi `/v1/embeddings` — 404. Sẽ fix khi upgrade Infinity.

### Kết quả thực tế (2026-03-16)
```
20 câu hỏi (10 VN + 10 EN)
Judge: Qwen2.5-1.5B-Instruct-AWQ (chính model đang serve)
Context: truncate 400 chars × top-3 chunks

Faithfulness:     0.8039  ✅  (target > 0.7)
```

---

## Các fixes thực tế trong quá trình deploy

```
Vấn đề                              Fix
─────────────────────────────────────────────────────────────────────────────
Jina v3 crash (flash_attn/CUDA)  →  Đổi sang BGE-M3 (không có custom CUDA code)

BGE-M3 optimum engine bị treo   →  Dùng --engine torch --device cpu
(stuck 2 tiếng không log gì)        (optimum/ONNX loader bị treo với model này)

Qdrant healthcheck fail          →  Image không có curl/wget
                                     → dùng bash /dev/tcp TCP redirect

Embedder 404 Not Found           →  Infinity v0.0.77 dùng /embeddings
                                     không phải /v1/embeddings

Context overflow (2069 > 2048)   →  Giảm max_tokens 1024 → 512
                                     mount config/ làm volume để hot-reload

pip dependency conflict          →  Pin đồng bộ:
                                     langchain-core==0.3.33
                                     langchain-text-splitters==0.3.3
                                     openai==1.58.1

config/ không mount vào container →  Thêm ../config:/app/config vào volumes
eval/ không mount vào container  →  Thêm ../eval:/app/eval vào volumes

GPU conflict vLLM + Jina         →  Jina chạy CPU (CUDA_VISIBLE_DEVICES="")
(RTX A2000 4GB)                      vLLM tăng gpu-memory-utilization 0.75 → 0.90

RAGAS score trả về list, không float → safe_score() — tính mean bỏ None/NaN
```

---

## Kết quả cuối cùng

```
┌─────────────────────────────────────────────────────────────┐
│  Stack                                                      │
│  ────────────────────────────────────────────────────────   │
│  Embedding:  BGE-M3 (1024-dim, multilingual, CPU)          │
│  Vector DB:  Qdrant v1.12.0  (1023 vectors, cosine)        │
│  LLM:        Qwen2.5-1.5B-Instruct-AWQ (RTX A2000 4GB)    │
│  API:        FastAPI + uvicorn (port 8000)                  │
│  UI:         Streamlit chat (port 8501)                     │
│                                                             │
│  Data                                                       │
│  ────────────────────────────────────────────────────────   │
│  40 PDF mock (20 EN + 20 VN)  → 1023 chunks                │
│  Chủ đề: lịch sử, địa lý, nội bộ fake, mật fake,          │
│           research paper, công nghệ                        │
│                                                             │
│  RAGAS (2026-03-16)                                         │
│  ────────────────────────────────────────────────────────   │
│  Faithfulness:     0.8039  ✅  (target > 0.7)              │
│  Answer Relevancy: N/A         (cần Infinity upgrade)      │
└─────────────────────────────────────────────────────────────┘
```
