from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
import os
import openai
from search_rerank import search_and_rerank

load_dotenv()
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')

if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

app = FastAPI(title='RAG Professor Recommender')

class QueryIn(BaseModel):
    query: str
    k: int = 5
    with_openai: bool = True

def build_prompt(query: str, results: list) -> str:
    """ساخت پرامپت برای LLM: نتایج را به صورت منبع‌دار می‌فرستیم و درخواست می‌کنیم 5 استاد را پیشنهاد دهد."""
    lines = []
    lines.append(f"کارفرما پرسیده: \"{query}\"\n")
    lines.append("مقالات بازیابی‌شده:\n")

    for i, r in enumerate(results, 1):
        authors = ', '.join(r.get('authors') or [])
        lines.append(
            f"{i}. Title: {r.get('title')}\n"
            f"   Authors: {authors}\n"
            f"   URL: {r.get('url')}\n"
            f"   Abstract: {r.get('abstract')[:800]}\n"
            f"   Score: {r.get('score'):.4f}\n"
        )

    lines.append(
        '\nلطفا ۵ استاد مناسب را به فارسی معرفی کن. '
        'برای هر استاد: نام، ۱-۲ جمله دلیل مرتبط بودن (ارجاع به مقاله/عنوان) و یک نمرهٔ تقریبی (۰-۱۰۰). '
        'خروجی را در قالب JSON شامل فیلدهای name, score, reason, sources بده.'
    )
    return "\n".join(lines)

@app.post('/search')
def api_search(q: QueryIn):
    results = search_and_rerank(q.query, top_k=q.k)

    if q.with_openai and OPENAI_API_KEY:
        prompt = build_prompt(q.query, results)

        response = openai.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "system", "content": "You are a helpful assistant."},
                      {"role": "user", "content": prompt}],
            temperature=0.2,
        )

        llm_output = response.choices[0].message.content.strip()
        return {"query": q.query, "results": results, "recommendations": llm_output}

    return {"query": q.query, "results": results}
