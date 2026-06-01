import streamlit as st
import google.generativeai as genai
import os
import numpy as np

# ۱. تنظیمات اولیه صفحه وب
st.set_page_config(page_title="SurenTech Pro RAG Bot", page_icon="🛡️", layout="centered")
st.title("🛡️ دستیار هوشمند پایگاه دانش سورن‌تک (نسخه RAG مقیاس‌پذیر)")
st.write("این بات با معماری واقعی RAG (تکه‌تکه کردن اسناد و جستجوی برداری) توسعه یافته است.")

# منوی سمت چپ برای دریافت API Key
api_key = st.sidebar.text_input("Gemini API Key", type="password", help="کلید API خود را وارد کنید")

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
                    # متن طولانی فایل را به تکه‌های ۵۰۰ کاراکتری تقسیم می‌کنیم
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
    
    # بارگذاری اسناد و آماده‌سازی برای سرچ
    with st.spinner("در حال پردازش و آماده‌سازی پایگاه دانش مقیاس‌پذیر..."):
        chunks_data = prepare_documents()

    # ۴. مدیریت تاریخچه چت (Memory)
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # نمایش چت‌های قبلی
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # دریافت سوال کاربر
    if user_query := st.chat_input("سوال خود را بپرسید..."):
        with st.chat_message("user"):
            st.markdown(user_query)
        st.session_state.messages.append({"role": "user", "content": user_query})

        with st.chat_message("assistant"):
            with st.spinner("در حال جستجوی برداری (Vector Search) در اسناد..."):
                try:
                    # الف) تبدیل سوال کاربر به بردار (Embedding)
                    query_emb_resp = genai.embed_content(
                        model="models/text-embedding-004",
                        contents=user_query
                    )
                    query_vector = query_emb_resp['embedding']

                    # ب) بردارسازی تکه‌های اسناد و پیدا کردن شبیه‌ترین تکه به سوال کاربر
                    best_chunk = None
                    highest_similarity = -1

                    for item in chunks_data:
                        # تبدیل تکه متن به بردار
                        chunk_emb_resp = genai.embed_content(
                            model="models/text-embedding-004",
                            contents=item["text"]
                        )
                        chunk_vector = chunk_emb_resp['embedding']
                        
                        # محاسبه میزان شباهت سوال با این تکه متن
                        similarity = cosine_similarity(query_vector, chunk_vector)
                        if similarity > highest_similarity:
                            highest_similarity = similarity
                            best_chunk = item

                    # ج) اگر شباهت خیلی کم بود یعنی سوال ربطی به شرکت ندارد
                    if highest_similarity < 0.3 or best_chunk is None:
                        response_text = "من فقط به سوالات مربوط به شرکت سورن‌تک پاسخ می‌دهم و اطلاعاتی در این زمینه در مستندات شرکت یافت نشد."
                    else:
                        # د) فرستادن «فقط و فقط تکه مرتبط» به LLM به عنوان Context
                        context_text = best_chunk["text"]
                        source_info = best_chunk["source"]
                        
                        system_instruction = f"""
                        شما کارشناس رسمی شرکت 'سورن‌تک' هستید. 
                        فقط بر اساس مستندات زیر به کاربر پاسخ دهید. اگر پاسخ در متن نیست، حدس نزنید.
                        لحن شما کاملاً اداری و محترمانه باشد.
                        
                        مستندات مرتبط بازیابی شده:
                        {context_text}
                        """
                        
                        model = genai.GenerativeModel(
                            model_name="gemini-1.5-flash",
                            system_instruction=system_instruction
                        )
                        
                        response = model.generate_content(user_query)
                        response_text = response.text + f"\n\n*(📌 منبع ارجاع: {source_info})*"

                    st.markdown(response_text)
                    st.session_state.messages.append({"role": "assistant", "content": response_text})

                except Exception as e:
                    st.error(f"خطایی رخ داد: {str(e)}")
else:
    st.info("💡 لطفاً برای فعال‌سازی سیستم RAG، کلید Gemini API خود را در منوی سمت چپ وارد کنید.")