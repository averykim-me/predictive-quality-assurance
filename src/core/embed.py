"""Local multilingual embeddings (offline). No data leaves the machine."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "models", "hf"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
from sentence_transformers import SentenceTransformer

_M = None
def model():
    global _M
    if _M is None:
        _M = SentenceTransformer("intfloat/multilingual-e5-small")
    return _M

def encode(texts, prefix="query: ", batch_size=64):
    return np.asarray(model().encode([prefix + (t or "")[:512] for t in texts],
                                     batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False))
