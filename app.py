import streamlit as st
import google.generativeai as genai
import os
import numpy as np
from dotenv import load_dotenv

# لود کردن فایل .env برای خواندن کلید امنیتی
load_dotenv()

# ۱. تنظیمات اولیه صفحه وب
st.set_page_config(page_title="SurenTech Pro RAG Bot", page_icon="🛡️", layout="centered")
st.title("🛡️ دستیار هوشمند پایگاه دانش سورن‌تک")
st.write("این مینی‌بات با معماری بهینه‌شده RAG، پردازش دسته‌ای بردارها (Batch Embedding) و امنیت بالا توسعه یافته است.")

# بررسی وجود کلید در فایل .env
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    api_key = st.sidebar.text_input("Gemini API Key", type="password", help="کلید API خود را وارد کنید")
else:
    st.sidebar.success("🔑 کلید API به صورت امن از محیط سیستم لود شد.")

# ۲. تابع تکه‌تکه کردن هوشمند متن (Chunking)
def get_text_chunks(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += (chunk_size - overlap)
    return chunks

# ۳. لود کردن و چانک‌بندی فایل‌های پوشه docs
def prepare_documents():
    all_chunks = []
    docs_path = "docs"
    if os.path.exists(docs_path):
        for filename in os.listdir(docs_path):
            if filename.endswith(".md") or filename.endswith(".txt"):
                with open(os.path.join(docs_path, filename), "r", encoding="utf-8") as f:
                    content = f.read()
                    chunks = get_text_chunks(content)
                    for idx, chunk in enumerate(chunks):
                        all_chunks.append({
                            "source": f"{filename} (تکه {idx+1})",
                            "text": chunk
                        })
    return all_chunks

# محاسبات ریاضی تشابه بردارها (Cosine Similarity)
def cosine_similarity(v1, v2):
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    return dot_product / (norm_v1 * norm_v2) if (norm_v1 * norm_v2) else 0

if api_key:
    genai.configure(api_key=api_key)
    
    # ساخت و کش کردن وکتور استور در Session State
    if "vector_store" not in st.session_state:
        with st.spinner("در حال پردازش اسناد و تولید بردارها به صورت دسته‌ای..."):
            chunks_data = prepare_documents()
            if chunks_data:
                try:
                    texts_to_embed = [item["text"] for item in chunks_data]
                    # 🔥 اصلاح شد: تغییر contents به content برای هماهنگی با کتابخانه گوگل
                    emb_resp = genai.embed_content(
                        model="models/text-embedding-004",
                        content=texts_to_embed
                    )
                    for i, embedding in enumerate(emb_resp['embedding']):
                        chunks_data[i]["embedding"] = embedding
                    st.session_state.vector_store = chunks_data
                except Exception as e:
                    st.error(f"خطا در ساخت وکتور استور: {str(e)}")
                    st.session_state.vector_store = []
            else:
                st.session_state.vector_store = []

    # ۴. مدیریت تاریخچه چت (Memory)
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if user_query := st.chat_input("سوال خود را بپرسید..."):
        with st.chat_message("user"):
            st.markdown(user_query)
        st.session_state.messages.append({"role": "user", "content": user_query})

        with st.chat_message("assistant"):
            with st.spinner("در حال جستجوی برداری هوشمند..."):
                try:
                    # 🔥 اصلاح شد: تغییر contents به content برای رفع ارور
                    query_emb_resp = genai.embed_content(
                        model="models/text-embedding-004",
                        content=user_query
                    )
                    query_vector = query_emb_resp['embedding']

                    scored_chunks = []
                    for item in st.session_state.get("vector_store", []):
                        similarity = cosine_similarity(query_vector, item["embedding"])
                        scored_chunks.append((similarity, item))

                    scored_chunks.sort(key=lambda x: x[0], reverse=True)

                    top_k = 3
                    relevant_chunks = [item for score, item in scored_chunks[:top_k] if score >= 0.3]

                    if not relevant_chunks:
                        response_text = "من فقط به سوالات مربوط به شرکت سورن‌تک پاسخ می‌دهم و اطلاعاتی در این زمینه در مستندات شرکت یافت نشد."
                    else:
                        context_text = "\n\n".join([item["text"] for item in relevant_chunks])
                        sources = ", ".join(list(set([item["source"] for item in relevant_chunks])))
                        
                        system_instruction = f"""
                        شما کارشناس رسمی شرکت 'سورن‌تک' هستید. 
                        فقط بر اساس مستندات مرتبط زیر به کاربر پاسخ دهید. اگر پاسخ در متن نیست، حدس نزنید.
                        لحن شما کاملاً اداری و محترمانه باشد.
                        
                        مستندات مرتبط بازیابی شده:
                        {context_text}
                        """
                        
                        model = genai.GenerativeModel(
                            model_name="gemini-1.5-flash",
                            system_instruction=system_instruction
                        )
                        
                        response = model.generate_content(user_query)
                        response_text = response.text + f"\n\n*(📌 منابع ارجاع: {sources})*"

                    st.markdown(response_text)
                    st.session_state.messages.append({"role": "assistant", "content": response_text})

                except Exception as e:
                    st.error(f"خطایی رخ داد: {str(e)}")
else:
    st.info("💡 لطفاً برای فعال‌سازی سیستم، کلید Gemini API خود را وارد کنید یا فایل .env را تنظیم کنید.")