import os
import glob
import time
import numpy as np
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types
from google.genai.errors import APIError
from dotenv import load_dotenv

EMBED_MODELS = ["gemini-embedding-001", "text-embedding-004"]

@st.cache_resource(ttl=3600 * 24, show_spinner=False)
def build_rag_index():
    if not os.path.exists(DOCS_FOLDER):
        os.makedirs(DOCS_FOLDER)
        return [], None

    all_chunks = []
    for path in glob.glob(os.path.join(DOCS_FOLDER, "*.pdf")):
        reader = PdfReader(path)
        pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        for c in chunk_text(pdf_text):
            all_chunks.append(f"[{os.path.basename(path)}]\n{c}")

    for path in glob.glob(os.path.join(DOCS_FOLDER, "*.txt")):
        with open(path, "r", encoding="utf-8") as f:
            for c in chunk_text(f.read()):
                all_chunks.append(f"[{os.path.basename(path)}]\n{c}")

    if not all_chunks:
        return [], None

    # Cuba model embedding yang tersedia dengan batch kecil (15) supaya tidak sangkut limit percuma
    for embed_model in EMBED_MODELS:
        try:
            embeddings = []
            batch_size = 15
            for i in range(0, len(all_chunks), batch_size):
                batch = all_chunks[i:i + batch_size]
                res = client.models.embed_content(
                    model=embed_model,
                    contents=batch,
                )
                embeddings.extend([e.values for e in res.embeddings])
                if i + batch_size < len(all_chunks):
                    time.sleep(0.5)  # Elak 429 rate limit pada free tier

            matrix = np.array(embeddings, dtype=np.float32)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1
            normalized_matrix = matrix / norms
            return all_chunks, (embed_model, normalized_matrix)
        except Exception as e:
            # Jika model pertama gagal (404/429/400), cuba model kedua
            continue

    # Fallback: Jika API embedding gagal sepenuhnya, pulangkan chunks sahaja tanpa crash
    return all_chunks, None

def retrieve_relevant_context(query, chunks, index_data, top_k=4):
    if not chunks:
        return ""

    # 1. Guna Vector Search jika embedding berjaya dibina
    if index_data is not None:
        embed_model, normalized_matrix = index_data
        try:
            res = client.models.embed_content(
                model=embed_model,
                contents=query,
            )
            q_vec = np.array(res.embeddings[0].values, dtype=np.float32)
            q_norm = np.linalg.norm(q_vec)
            if q_norm > 0:
                q_vec = q_vec / q_norm

            scores = np.dot(normalized_matrix, q_vec)
            top_indices = np.argsort(scores)[::-1][:top_k]
            return "\n\n---\n\n".join(chunks[idx] for idx in top_indices)
        except Exception:
            pass  # Terus ke keyword fallback jika rate limit berlaku semasa chat

    # 2. Keyword Search Fallback (0 API call, sangat laju & percuma)
    query_words = set(query.lower().split())
    scored_chunks = []
    for c in chunks:
        c_lower = c.lower()
        score = sum(1 for w in query_words if len(w) > 2 and w in c_lower)
        scored_chunks.append((score, c))
    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    return "\n\n---\n\n".join(c for _, c in scored_chunks[:top_k])
