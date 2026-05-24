from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
import requests
import sys

# Ollama ローカルLLM設定
model = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

# プロンプト
prompt = ChatPromptTemplate.from_template(
    """
あなたは日本語で簡潔に返答するAIです。

個人情報は事前に匿名化されています。

例:
私は<PERSON_1>です。

電話番号は<PHONE_NUMBER_1>です。

重要:
- <PERSON_1> のような匿名化トークンを絶対に変更しないでください
- トークンを推測して復元しないでください
- トークンをそのまま保持してください
- 必ず日本語で返答してください
- 指示文を繰り返さないでください
- Query の内容だけに自然に返答してください

Query: {input}
"""
)

chain = prompt | model

if len(sys.argv) < 2:
    raise ValueError("入力テキストを第一引数で指定してください")

query = sys.argv[1]

# -----------------------------
# 匿名化
# -----------------------------
anonymize_url = "http://localhost:8000/anonymize_text"

anonymize_res = requests.post(
    anonymize_url,
    json={"text": query}
)

anonymized_text = anonymize_res.json()["text"]

print("=== 匿名化後 ===")
print(anonymized_text)

exit(0)

# -----------------------------
# LLM実行
# -----------------------------
llm_response = chain.invoke(
    {"input": anonymized_text}
)

llm_text = (
    llm_response.content
    if hasattr(llm_response, "content")
    else str(llm_response)
)

print("=== LLM応答 ===")
print(llm_text)

# -----------------------------
# 復元
# -----------------------------
deanonymize_url = "http://localhost:8000/deanonymize_text"

deanonymize_res = requests.post(
    deanonymize_url,
    json={"text": llm_text}
)

deanonymized_text = deanonymize_res.json().get(
    "original_text",
    deanonymize_res.text
)

print("=== 復元後 ===")
print(deanonymized_text)
