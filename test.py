import requests

body = {
    "model": "llama3",
    "prompt": "Generate a very short clinical note for a 65-year-old non-smoking woman with lung cancer.",
    "stream": False,
}
print(requests.post("http://localhost:11434/api/generate", json=body).json())
