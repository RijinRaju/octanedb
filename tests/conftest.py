import zlib

import numpy as np
import pytest

from octanedb.embeddings import clear_model_cache


DIM = 256
_STOP = {"a", "an", "and", "is", "the", "in", "of", "with", "that", "on", "used", "this"}


def _bag_of_words(texts, dim=DIM):
    """Deterministic toy embedding: hashed bag of content words, L2-normalised."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in text.lower().split():
            word = word.strip(".,!?")
            if word and word not in _STOP:
                out[i, zlib.crc32(word.encode()) % dim] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms > 0, norms, 1.0)


def fake_embed(texts):
    return _bag_of_words(list(texts))


@pytest.fixture
def embed():
    return fake_embed


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.fixture(autouse=True)
def _clean_model_cache():
    yield
    clear_model_cache()


FRUITS = [
    ("apple", "Apple is a sweet and crunchy fruit that grows on trees", {"category": "temperate", "price": 3}),
    ("banana", "Banana is a yellow tropical fruit rich in potassium", {"category": "tropical", "price": 1}),
    ("mango", "Mango is a sweet tropical fruit with a large seed", {"category": "tropical", "price": 5}),
    ("orange", "Orange is a citrus fruit with a bright orange peel", {"category": "citrus", "price": 2}),
    ("lemon", "Lemon is a sour citrus fruit used in drinks", {"category": "citrus", "price": 2}),
]


@pytest.fixture
def fruits():
    return FRUITS
