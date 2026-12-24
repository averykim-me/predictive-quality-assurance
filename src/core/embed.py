"""Local multilingual embeddings. No text leaves the machine.

The model is read from HF_HOME (default: models/hf) without network access. Run sample/download_model.py once to put it there.
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "models", "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")              # only sample/download_model.py turns these off
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL = "intfloat/multilingual-e5-small"
_M = None
def model():
    global _M
    if _M is None:
        try:
            _M = SentenceTransformer(MODEL)
        except OSError as e:
            raise RuntimeError(f"{MODEL} could not be loaded from {os.environ['HF_HOME']}. "
                               "If it was never downloaded, run once: python sample/download_model.py") from e
    return _M

def encode(texts, prefix="query: ", batch_size=64):
    return np.asarray(model().encode([prefix + (t or "")[:512] for t in texts],
                                     batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False))
