import streamlit as st
import requests
import os

RAG_API_URL = os.getenv("RAG_API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="RAG Pipeline Demo",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG Pipeline Demo")
st.caption("Powered by BGE-M3 + Qdrant + Qwen2.5-1.5B-AWQ")

# Sidebar: settings + health
with st.sidebar:
    st.header("⚙️ Cài đặt")
    top_k = st.slider("Top-K chunks", min_value=1, max_value=10, value=5)
    show_sources = st.toggle("Hiện nguồn tài liệu", value=True)
    show_contexts = st.toggle("Hiện nội dung chunks", value=False)

    st.divider()
    st.header("🔍 Health Check")
    if st.button("Kiểm tra services"):
        try:
            r = requests.get(f"{RAG_API_URL}/health", timeout=5)
            data = r.json()
            for svc, status in data["services"].items():
                icon = "✅" if status == "ok" else "❌"
                st.write(f"{icon} **{svc}**: {status}")
            overall = "✅ OK" if data["status"] == "ok" else "⚠️ Degraded"
            st.info(f"Overall: {overall}")
        except Exception as e:
            st.error(f"Không kết nối được: {e}")

    st.divider()
    st.header("💡 Gợi ý câu hỏi")
    suggestions = [
        "Hai Bà Trưng là ai?",
        "Chiến thắng Bạch Đằng 938",
        "What caused World War II?",
        "Đỉnh Fansipan cao bao nhiêu?",
        "AWQ vs GPTQ quantization",
        "Nhà Trần và quân Nguyên Mông",
        "TechViet Q3 2025 revenue",
        "HNSW indexing in RAG systems",
    ]
    for s in suggestions:
        if st.button(s, use_container_width=True, key=f"sug_{s}"):
            st.session_state["pending_query"] = s

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and show_sources and msg.get("sources"):
            with st.expander("📎 Nguồn tài liệu"):
                for src in msg["sources"]:
                    st.code(src)
        if msg["role"] == "assistant" and show_contexts and msg.get("contexts"):
            with st.expander("📄 Nội dung chunks"):
                for i, ctx in enumerate(msg["contexts"], 1):
                    st.markdown(f"**Chunk {i}:**")
                    st.text(ctx[:500] + ("..." if len(ctx) > 500 else ""))
                    st.divider()

# Handle suggestion click
if "pending_query" in st.session_state:
    query = st.session_state.pop("pending_query")
    st.session_state._inject_query = query

# Chat input
query = st.chat_input("Hỏi về nội dung trong tài liệu...")

# Handle injected query from sidebar
if hasattr(st.session_state, "_inject_query"):
    query = st.session_state._inject_query
    del st.session_state._inject_query

if query:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Query RAG API
    with st.chat_message("assistant"):
        with st.spinner("Đang tìm kiếm trong tài liệu..."):
            try:
                resp = requests.post(
                    f"{RAG_API_URL}/query",
                    json={"query": query, "top_k": top_k},
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()
                answer = data["answer"]
                sources = data.get("sources", [])
                contexts = data.get("contexts", [])

                st.markdown(answer)

                if show_sources and sources:
                    with st.expander("📎 Nguồn tài liệu"):
                        for src in sources:
                            st.code(src)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "contexts": contexts,
                })

            except requests.exceptions.ConnectionError:
                msg = "❌ Không kết nối được RAG API. Kiểm tra `docker compose ps`."
                st.error(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})
            except requests.exceptions.Timeout:
                msg = "⏱️ Timeout — LLM đang bận, thử lại sau."
                st.warning(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})
            except Exception as e:
                msg = f"❌ Lỗi: {e}"
                st.error(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})

# Clear chat button
if st.session_state.messages:
    if st.button("🗑️ Xóa lịch sử chat", type="secondary"):
        st.session_state.messages = []
        st.rerun()
