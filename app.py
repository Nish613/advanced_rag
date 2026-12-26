import os
import tempfile

import streamlit as st

from agent_graph import build_rag_graph
from rag_engine import AcademicHybridRAG


st.set_page_config(
    page_title="Academic Research RAG",
    layout="wide",
)
st.title("Academic Research Paper Assistant")

if "rag" not in st.session_state:
    st.session_state.rag = AcademicHybridRAG()
    st.session_state.graph = build_rag_graph(st.session_state.rag)

if "messages" not in st.session_state:
    st.session_state.messages = []

def manage_library(rag):
    counts = rag.document_counts()
    st.subheader("Manage knowledge base")
    st.caption(f"{len(counts)} PDFs | {sum(counts.values()):,} chunks")
    if "removed_count" in st.session_state:
        st.success(f"Removed {st.session_state.pop('removed_count')} chunks.")
    if not counts:
        st.caption("No PDFs indexed yet.")
        return

    names = sorted(counts, key=str.casefold)
    st.markdown("**Indexed PDFs**")
    with st.container(height=230 if len(names) > 6 else "content", border=True):
        for name in names:
            st.text(f"{name}  |  {counts[name]:,} chunks")

    pending = st.session_state.get("pending_removal")
    if pending:
        st.warning(f"Remove {sum(counts[name] for name in pending)} chunks from the index? "
                   "This cannot be undone. Original files and chat history will stay.")
        for name in pending:
            st.text(name)
        if st.button("Cancel", key="cancel_remove"):
            del st.session_state.pending_removal
            st.rerun()
        if st.button("Confirm deletion", key="confirm_remove", type="primary"):
            try:
                st.session_state.removed_count = rag.delete_sources(pending)
            except Exception as error:
                st.error(f"Could not complete deletion. {error}")
                return
            del st.session_state.pending_removal
            st.rerun()
        return

    selected = st.multiselect(
        "PDFs to remove", names, key="remove_pdfs",
        format_func=lambda name: f"{name} ({counts[name]} chunks)",
    )
    if st.button("Delete selected PDFs", disabled=not selected, key="remove_selected"):
        st.session_state.pending_removal = selected.copy()
        st.rerun()
    if st.button("Clear knowledge base", key="clear_library"):
        st.session_state.pending_removal = names
        st.rerun()


with st.sidebar:
    st.header("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload reference PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Ingest PDFs", disabled=bool(st.session_state.get("pending_removal"))) and uploaded_files:
        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            try:
                count = st.session_state.rag.ingest_pdf(
                    temp_path,
                    source_name=uploaded_file.name,
                )
                st.success(f"Indexed {count} chunks from {uploaded_file.name}")
            except ValueError as error:
                st.warning(f"{uploaded_file.name} skipped. {error}")
            except Exception as error:
                st.error(f"Could not index {uploaded_file.name}: {error}")
            finally:
                os.remove(temp_path)

    manage_library(st.session_state.rag)
    use_external = st.checkbox(
        "Verify with Semantic Scholar",
        value=False,
    )


def show_search(papers):
    if papers is None:
        return
    if not papers:
        st.info("Semantic Scholar found no matches. Only local evidence was available.")
        return
    if "error" in papers[0]:
        st.warning(f"Semantic Scholar unavailable. {papers[0]['error']} Only local evidence was available.")
        return

    st.success(f"Semantic Scholar returned {len(papers)} results. These are search matches, not verified claims.")
    with st.expander("View Semantic Scholar results"):
        for paper in papers:
            st.text(f"{paper['title']} ({paper.get('year') or 'Year unavailable'})")
            authors = [a['name'] for a in paper.get('authors') or [] if a.get('name')]
            st.text(", ".join(authors) or "Authors unavailable")
            url = paper.get('url')
            if url and url.startswith("https://"):
                st.markdown(f"[Open paper]({url})")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_search(message.get("papers"))

prompt = st.chat_input(
    "Ask for literature synthesis, a section draft, or research gaps..."
)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving, reranking, and verifying citations..."):
            result = st.session_state.graph.invoke(
                {
                    "question": prompt,
                    "use_external_search": use_external,
                    "local_context": [],
                    "external_papers": [],
                    "draft_answer": "",
                    "final_answer": "",
                }
            )

            answer = result["final_answer"]
            st.markdown(answer)
            papers = result["external_papers"] if use_external else None
            show_search(papers)

            with st.expander("View retrieved sources"):
                for chunk in result["local_context"]:
                    st.caption(
                        f"**{chunk['source']} (p.{chunk['page']})** "
                        f"| Rerank score: {chunk['rerank_score']:.3f}"
                    )
                    st.write(chunk["text"][:500])

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "papers": papers}
    )

