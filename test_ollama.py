
import ollama

response = ollama.chat(
    model="qwen2.5-coder:3b",
    messages=[
        {
            "role": "user",
            "content": "Explain the determinant of a 2x2 matrix with an example."
        }
    ]
)

print(response["message"]["content"])
