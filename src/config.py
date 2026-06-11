from pathlib import Path
import os


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DB_DIR = ROOT_DIR / "db"
OUTPUT_DIR = ROOT_DIR / "outputs"

PRODUCTS_CSV = DATA_DIR / "products.csv"
EVAL_CASES_CSV = DATA_DIR / "eval_cases.csv"
DB_PATH = DB_DIR / "retail_qa.sqlite"

DEFAULT_TOP_K = int(os.getenv("TOP_K", "5"))
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "auto").lower()
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))

CLIP_MODEL_NAME = os.getenv(
    "CLIP_MODEL_NAME",
    "sentence-transformers/clip-ViT-B-32-multilingual-v1",
)

QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "").rstrip("/")
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen-plus")
QWEN_OLLAMA_MODEL = os.getenv("QWEN_OLLAMA_MODEL", "")

