"""Shared test setup.

The real embedding model is downloaded from Hugging Face and the answers come
from a local Ollama server. The tests replace the model with a small word-count
embedding, so they run offline in seconds.
"""
import os
import re
import sys
import zlib

import pytest
from langchain_community import embeddings
from langchain_core.embeddings import Embeddings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class FakeEmbeddings(Embeddings):
    """Texts that share words get similar vectors."""

    def __init__(self, **kwargs):
        pass

    def embed_query(self, text):
        vector = [0.0] * 256
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % 256] += 1.0
        return vector

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


# retrieval.py loads the model on import, so this must happen first.
embeddings.HuggingFaceEmbeddings = FakeEmbeddings


@pytest.fixture
def samples():
    return os.path.join(ROOT, "SAMPLES_FLOWQUERY")
