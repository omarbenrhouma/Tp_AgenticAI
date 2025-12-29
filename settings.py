# settings.py
import os
from dotenv import load_dotenv

load_dotenv()  # ← OBLIGATOIRE

HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")
HF_MODEL = os.getenv(
    "HF_MODEL",
    "huggingface/meta-llama/Meta-Llama-3-8B-Instruct",
)

SERPER_API_KEY = os.getenv("SERPER_API_KEY")

if HUGGINGFACE_API_KEY is None:
    raise RuntimeError("Missing HUGGINGFACE_API_KEY in .env")
