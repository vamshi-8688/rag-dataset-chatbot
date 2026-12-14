
import os
import streamlit as st
from openai import OpenAI

FALLBACK = "I could not find this information in the provided dataset."


def create_client():
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets.get("OPENAI_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing. Configure it in Streamlit Secrets.")

    return OpenAI(api_key=api_key)


def generate_answer(question, retrieved_items, model_name=None):
    if not retrieved_items:
        return FALLBACK

    client = create_client()
    model_name = model_name or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    context_parts = []
    for i, item in enumerate(retrieved_items, start=1):
        context_parts.append(f"[Source {i}]\n{item.text}\n")

    context = "\n".join(context_parts)

    system_prompt = f"""
You are a dataset question-answering assistant.
Use ONLY the information explicitly stated in the supplied dataset context.
Do not use prior knowledge, assumptions, outside facts, or inferred details.
If the context does not explicitly contain enough information to answer the
question, respond with exactly this sentence:
{FALLBACK}
You may combine facts from multiple supplied records only when they do not
conflict. Do not invent numbers, dates, fees, policies, or explanations.
Keep the answer concise. Do not claim that a source says something it does not.
"""

    response = client.chat.completions.create(
        model=model_name,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"DATASET CONTEXT:\n{context}\n\nQUESTION:\n{question}",
            },
        ],
    )

    answer = response.choices[0].message.content
    return answer.strip() if answer else FALLBACK
