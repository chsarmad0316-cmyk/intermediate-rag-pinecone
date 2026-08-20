from groq import Groq

FALLBACK = "The answer is not available in the provided document."

SYSTEM_PROMPT = """You are a strict document question-answering assistant.
Answer ONLY using the supplied context.
Do not use outside knowledge.
If the context does not contain enough information to answer the question, reply exactly:
"The answer is not available in the provided document."
Keep the answer concise and factual.
"""

def generate_answer(query: str, matches: list, groq_api_key: str) -> str:
    if not matches:
        return FALLBACK

    context_parts = []
    for i, m in enumerate(matches, start=1):
        meta = m["metadata"]
        context_parts.append(
            f"[Source {i} | Document: {meta.get('document_name')} | "
            f"Page: {meta.get('page_number')} | Similarity: {m['score']:.4f}]\n"
            f"{meta.get('text', '')}"
        )

    context = "\n\n".join(context_parts)

    client = Groq(api_key=groq_api_key)
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        temperature=0,
        max_tokens=700,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{query}",
            },
        ],
    )
    return response.choices[0].message.content.strip()
