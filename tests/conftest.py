import os
import tempfile

# Importing the ASGI application initializes its store and seeded analysis.
store = tempfile.TemporaryDirectory()
os.environ["RETAIN_DB"] = store.name + "/seed.db"
os.environ.pop("LANGFUSE_BASE_URL", None)
for key in [
    "RETAIN_DATABASE_URL",
    "QDRANT_URL",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_REVIEW_MODEL",
]:
    os.environ.pop(key, None)
