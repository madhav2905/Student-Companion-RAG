import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Model Names
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
LLM_MODEL_NAME = "llama-3.3-70b-versatile"

# Vector Store Paths
CHROMA_PERSIST_DIR = "data/chroma_db"
COLLECTION_NAME = "student_companion_docs"

# Text Splitting Hyperparameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100