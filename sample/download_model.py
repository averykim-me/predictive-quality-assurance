"""Download the embedding model once into HF_HOME (default: models/hf). Every other script then loads it without network access."""

import os, sys

os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "0"  # must be set before core.embed is imported
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from core.embed import MODEL, REVISION, encode

if __name__ == "__main__":
    print(
        f"{MODEL} (revision {REVISION[:8]}) is ready in {os.path.normpath(os.environ['HF_HOME'])} ({encode(['test']).shape[1]} dimensions)"
    )
