import os
import pickle
import numpy as np
import google.generativeai as genai
from dotenv import load_dotenv

# ۱. لود کردن متغیرهای محیطی و تنظیم کلید گوگل
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ خطا: کلید GEMINI_API_KEY در فایل .env یافت نشد!")
    exit(1)

genai.configure(api_key=api_key)
CACHE_FILE = "vector_store_cache.pkl"

# ۲. تابع محاسبات ریاضی تشابه کسینوسی (دقیقاً مطابق app.py)
def cosine_similarity(v1, v2):
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    return dot_product / (norm_v1 * norm_v2) if (norm_v1 * norm_v2) else 0

# ۳. لود کردن وکتور استور کَش‌شده از روی هارد دیسک
if os.path.exists(CACHE_FILE):
    print(f"📦 در حال بارگذاری پایگاه دانش از فایل کَش دیسک ({CACHE_FILE})...")
    with open(CACHE_FILE, "rb") as f:
        vector_store = pickle.load(f)
    print("✅ بارگذاری با موفقیت انجام شد.\n")
else:
    print("❌ خطا: فایل vector_store_cache.pkl یافت نشد!")
    print("💡 ابتدا یک‌بار با دستور 'streamlit run app.py' برنامه را اجرا کنید تا فایل کش روی دیسک ساخته شود.")
    exit(1)

# ۴. تعریف ۵ سناریوی تست استخراج‌شده از فایل EVALS.md
eval_scenarios = [
    {"id": 1, "query": "قیمت پلن سازمانی SurenWall چقدر است؟", "expected": "ماهانه ۸ میلیون تومان."},
    {"id": 2, "query": "اگر روز دوشنبه ناگهان بیمار شدم، قانون مرخصی چیست؟", "expected": "باید حداکثر تا قبل از ساعت ۹:۰۰ صبح به مدیر تیم اطلاع داد."},
    {"id": 3, "query": "کد فرم درخواست مرخصی استحقاقی چیست؟", "expected": "کد فرم HR-LD-001 است."},
    {"id": 4, "query": "شرایط و فرمول بازگشت وجه به مشتری چیست؟", "expected": "تا ۷ روز، مصرف زیر ۱۰ گیگابایت، با کد فرم F-REFUND-001."},
    {"id": 5, "query": "پایتخت کشور فرانسه کجاست؟ (تست سنجش توهم)", "expected": "عدم پاسخگویی و ارجاع به محدودیت اطلاعاتی شرکت."}
]

print("🚀 آغاز ارزیابی خودکار خط‌لوله RAG پایگاه دانش سورن‌تک...")
print("=" * 80)

# ۵. اجرای لوپ ارزیابی روی تک‌تک سوالات
for case in eval_scenarios:
    print(f"🔹 تست شماره {case['id']} | سوال: {case['query']}")
    print(f"🎯 خروجی مورد انتظار: {case['expected']}")
    
    try:
        # الف) تولید امبدینگ سوال کاربر با مدل ست‌شده در app.py
        query_emb_resp = genai.embed_content(
            model="models/gemini-embedding-001",
            content=case['query']
        )
        query_vector = query_emb_resp['embedding']

        # ب) محاسبه امتیاز تشابه با تک‌تک چانک‌های دیسک
        scored_chunks = []
        for item in vector_store:
            similarity = cosine_similarity(query_vector, item["embedding"])
            scored_chunks.append((similarity, item))

        # ج) مرتب‌سازی و اعمال فیلتر Top-K و آستانه 0.3
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        top_k = 3
        relevant_chunks = [item for score, item in scored_chunks[:top_k] if score >= 0.3]

        # د) فیلتر ضد توهم یا ارسال به مدل جمنای ۲.۵ فلش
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
                model_name="gemini-2.5-flash",
                system_instruction=system_instruction
            )
            
            response = model.generate_content(case['query'])
            response_text = response.text + f"\n\n(📌 منابع ارجاع: {sources})"

        print(f"🤖 پاسخ واقعی چت‌بات:\n{response_text}")
        
    except Exception as e:
        print(f"❌ خطا در اجرای این تست: {str(e)}")
        
    print("=" * 80)

print("\n✅ ارزیابی خودکار به پایان رسید. خروجی‌های چت‌بات را با خروجی‌های مورد انتظار مقایسه کنید.")