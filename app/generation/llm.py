from openai import OpenAI
from app.config.settings import (
    OPENROUTER_API_KEY,
    MODEL_NAME
)

client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

def generate_answer(context, question ,memory_context=""):

    prompt = f"""
You are a helpful AI assistant.

Conversation History:
{memory_context}

Context:
{context}

Question:
{question}

Answer using the provided context.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content