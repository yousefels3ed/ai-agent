#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
المرحلة الخامسة — أول AI Agent

الـ Agent = نموذج لغوي (Gemini) + أدوات + حلقة:
    يفكر -> يختار أداة -> ينفذها -> يشوف النتيجة -> يكرر أو يجاوب

الأدوات اللي عندنا:
    1) search_documents : بيدور في مستندات الـ RAG بتاعتك (نفس شغل المرحلة الرابعة)
    2) calculator       : آلة حاسبة

التشغيل:
    1) هات مفتاح مجاني من https://aistudio.google.com/apikey
    2) في PowerShell:  $env:GEMINI_API_KEY="المفتاح-بتاعك"
    3) python agent.py "سؤالك"

ملحوظة: الإجابة العربية بتتحفظ في answer.html عشان التيرمينال بيبوظ العربي.
"""

import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------- الإعدادات
API_KEY = os.environ.get("GEMINI_API_KEY")
MODEL = "gemini-2.5-flash"  # موديل مجاني وبيدعم استخدام الأدوات
API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{MODEL}:generateContent"
)

SYSTEM_PROMPT = (
    "انت مساعد ذكي. عندك أداتين: البحث في المستندات والآلة الحاسبة. "
    "لو السؤال عن موضوع في المستندات استخدم أداة البحث، "
    "ولو فيه حساب استخدم الآلة الحاسبة، ولو السؤال فيه الاتنين استخدم الأداتين. "
    "جاوب بالعربي ببساطة ووضوح."
)

# ------------------------------------------------- الأداة 1: البحث في المستندات
# دي نفس فكرة المرحلة الرابعة (TF-IDF) بس مختصرة، لأنها دلوقتي مجرد أداة.


def tokenize(text: str) -> list:
    return re.findall(r"\w+", text.lower())


def load_chunks() -> list:
    docs_dir = Path(__file__).parent / "documents"
    chunks = []
    for path in sorted(docs_dir.glob("*.txt")):
        for para in path.read_text(encoding="utf-8").split("\n\n"):
            para = para.strip()
            if len(para) > 30:  # نتجاهل العناوين القصيرة
                chunks.append((path.name, para))
    return chunks


def build_index(chunks: list):
    tokenized = [tokenize(text) for _, text in chunks]
    df = Counter()
    for toks in tokenized:
        for tok in set(toks):
            df[tok] += 1
    n = len(chunks)
    idf = {tok: math.log((n + 1) / (df[tok] + 1)) + 1 for tok in df}
    vectors = []
    for toks in tokenized:
        tf = Counter(toks)
        vec = {tok: (tf[tok] / len(toks)) * idf[tok] for tok in tf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vectors.append({tok: v / norm for tok, v in vec.items()})
    return idf, vectors


CHUNKS = load_chunks()
IDF, VECTORS = build_index(CHUNKS)


def search_documents(query: str) -> str:
    """يدور في المستندات ويرجع أقرب مقطعين للسؤال."""
    toks = [t for t in tokenize(query) if t in IDF]
    if not toks:
        return "لا توجد نتائج في المستندات."
    tf = Counter(toks)
    qvec = {t: (tf[t] / len(toks)) * IDF[t] for t in tf}
    norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
    qvec = {t: v / norm for t, v in qvec.items()}

    scores = []
    for i, vec in enumerate(VECTORS):
        score = sum(qvec.get(t, 0.0) * v for t, v in vec.items())
        scores.append((score, i))
    scores.sort(reverse=True)

    results = []
    for score, i in scores[:2]:
        if score > 0.05:
            name, text = CHUNKS[i]
            results.append(f"[{name}] {text}")
    return "\n\n".join(results) if results else "لا توجد نتائج في المستندات."


# ------------------------------------------------------- الأداة 2: الآلة الحاسبة


def calculator(expression: str) -> str:
    """يحسب تعبير حسابي زي 25*4+10 — أرقام وعمليات بس، مفيش كود."""
    if not re.fullmatch(r"[0-9+\-*/(). ]+", expression):
        return "خطأ: تعبير غير مسموح."
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception:
        return "خطأ في الحساب."


TOOLS = {
    "search_documents": search_documents,
    "calculator": calculator,
}

# --------------------------- تعريف الأدوات للنموذج (عشان يعرف يستخدمها إمتى)
TOOL_DECLARATIONS = [
    {
        "name": "search_documents",
        "description": "Search the local documents about RAG, embeddings, "
        "vector databases, LLMs and AI agents. Use it for questions "
        "about these topics.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query"}
            },
            "required": ["query"],
        },
    },
    {
        "name": "calculator",
        "description": "Calculate an arithmetic expression, e.g. 25*4+10. "
        "Use it for any math in the question.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The arithmetic expression",
                }
            },
            "required": ["expression"],
        },
    },
]

# ------------------------------------------------------------ الكلام مع Gemini


def call_gemini(contents: list) -> dict:
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
        "tools": [{"function_declarations": TOOL_DECLARATIONS}],
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": API_KEY,
        },
    )
    try:
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")[:300]
        raise SystemExit(f"Gemini API error {error.code}: {details}")


# --------------------------------------------------------------- حلقة الـ Agent
# دي قلب الموضوع: النموذج يقرر، احنا ننفذ الأداة، ونرجعله النتيجة.


def run_agent(question: str, max_steps: int = 5):
    contents = [{"role": "user", "parts": [{"text": question}]}]
    trace = []  # بنسجل كل خطوة عشان تشوف الـ Agent فكر إزاي

    for step in range(1, max_steps + 1):
        data = call_gemini(contents)
        content = data["candidates"][0]["content"]
        contents.append(content)  # رد النموذج بيضاف للمحادثة

        calls = [
            part["functionCall"]
            for part in content.get("parts", [])
            if "functionCall" in part
        ]

        if not calls:
            # النموذج مطلبش أداة = دي الإجابة النهائية
            answer = "".join(
                part.get("text", "") for part in content.get("parts", [])
            )
            return answer, trace

        # النموذج طلب أداة (أو أكتر) — ننفذها ونرجعله النتيجة
        responses = []
        for call in calls:
            name, args = call["name"], call.get("args", {})
            result = TOOLS[name](**args)
            trace.append((name, args, result))
            print(f"[step {step}] tool: {name}({args})")
            responses.append(
                {
                    "functionResponse": {
                        "name": name,
                        "response": {"result": result},
                    }
                }
            )
        contents.append({"role": "user", "parts": responses})

    return "وصلت لأقصى عدد خطوات من غير إجابة نهائية.", trace


# ------------------------------------------------- حفظ الإجابة في صفحة HTML
# عشان العربي يظهر سليم في المتصفح بدل ما يتقطع في التيرمينال


def save_html(question: str, trace: list, answer: str) -> None:
    if trace:
        steps = "".join(
            f"<li>استخدم أداة <b>{name}</b> بالمدخلات: "
            f"{json.dumps(args, ensure_ascii=False)}</li>"
            for name, args, _ in trace
        )
    else:
        steps = "<li>جاوب مباشرة من غير أدوات</li>"
    html = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<title>إجابة الـ Agent</title>
<style>body{{font-family:sans-serif;max-width:700px;margin:40px auto;line-height:1.9;padding:0 16px}}</style>
</head>
<body>
<h2>السؤال</h2>
<p>{question}</p>
<h2>خطوات الـ Agent</h2>
<ol>{steps}</ol>
<h2>الإجابة</h2>
<p>{answer}</p>
</body>
</html>"""
    out = Path(__file__).parent / "answer.html"
    out.write_text(html, encoding="utf-8")


# ------------------------------------------------------------------- البداية


def main() -> None:
    if not API_KEY:
        print("You need a Gemini API key first:")
        print("1) Get a free key from https://aistudio.google.com/apikey")
        print('2) In PowerShell run:  $env:GEMINI_API_KEY="your-key-here"')
        print('3) Then run again:     python agent.py "your question"')
        sys.exit(1)

    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = input("Ask the agent: ").strip()

    answer, trace = run_agent(question)
    save_html(question, trace, answer)
    print("Done. Open answer.html in your browser to read the answer.")


if __name__ == "__main__":
    main()
