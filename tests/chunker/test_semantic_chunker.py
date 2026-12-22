import time

import numpy as np
import pytest
from sentence_transformers import SentenceTransformer
from tokenizers import Tokenizer

from chonkie.chunker.semantic import SemanticChunk, SemanticChunker, SemanticSentence


@pytest.fixture
def tokenizer():
    return Tokenizer.from_pretrained("gpt2")


@pytest.fixture
def sample_text():
    text = """The process of text chunking in RAG applications represents a delicate balance between competing requirements. On one side, we have the need for semantic coherence – ensuring that each chunk maintains meaningful context that can be understood and processed independently. On the other, we must optimize for information density, ensuring that each chunk carries sufficient signal without excessive noise that might impede retrieval accuracy. In this post, we explore the challenges of text chunking in RAG applications and propose a novel approach that leverages recent advances in transformer-based language models to achieve a more effective balance between these competing requirements."""
    return text


@pytest.fixture
def embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def test_semantic_chunker_initialization(tokenizer, embedding_model):
    """Test that the SemanticChunker can be initialized with required parameters."""
    chunker = SemanticChunker(
        tokenizer=tokenizer,
        embedding_model=embedding_model,
        max_chunk_size=512,
        similarity_threshold=0.5,
    )

    assert chunker is not None
    assert chunker.tokenizer == tokenizer
    assert chunker.max_chunk_size == 512
    assert chunker.similarity_threshold == 0.5
    assert chunker.sentence_mode == "heuristic"
    assert chunker.initial_sentences == 1


def test_semantic_chunker_initialization_sentence_transformer(tokenizer):
    """Test that the SemanticChunker can be initialized with SentenceTransformer model."""
    chunker = SemanticChunker(
        tokenizer=tokenizer,
        embedding_model="all-MiniLM-L6-v2",
        max_chunk_size=512,
        similarity_threshold=0.5,
    )

    assert chunker is not None
    assert chunker.tokenizer == tokenizer
    assert chunker.max_chunk_size == 512
    assert chunker.similarity_threshold == 0.5
    assert chunker.sentence_mode == "heuristic"
    assert chunker.initial_sentences == 1


def test_semantic_chunker_chunking(tokenizer, embedding_model, sample_text):
    """Test that the SemanticChunker can chunk a sample text."""
    chunker = SemanticChunker(
        tokenizer=tokenizer,
        embedding_model="all-MiniLM-L6-v2",
        max_chunk_size=512,
        similarity_threshold=0.5,
    )
    chunks = chunker.chunk(sample_text)

    assert len(chunks) > 0
    assert isinstance(chunks[0], SemanticChunk)
    assert all([chunk.token_count <= 512 for chunk in chunks])
    assert all([chunk.token_count > 0 for chunk in chunks])
    assert all([chunk.text is not None for chunk in chunks])
    assert all([chunk.start_index is not None for chunk in chunks])
    assert all([chunk.end_index is not None for chunk in chunks])
    assert all([chunk.sentences is not None for chunk in chunks])


def test_semantic_chunker_empty_text(tokenizer, embedding_model):
    """Test that the SemanticChunker can handle empty text input."""
    chunker = SemanticChunker(
        tokenizer=tokenizer,
        embedding_model=embedding_model,
        max_chunk_size=512,
        similarity_threshold=0.5,
    )
    chunks = chunker.chunk("")

    assert len(chunks) == 0


def test_semantic_chunker_single_sentence(tokenizer, embedding_model):
    """Test that the SemanticChunker can handle text with a single sentence."""
    chunker = SemanticChunker(
        tokenizer=tokenizer,
        embedding_model=embedding_model,
        max_chunk_size=512,
        similarity_threshold=0.5,
    )
    chunks = chunker.chunk("This is a single sentence.")

    assert len(chunks) == 1
    assert chunks[0].text == "This is a single sentence."
    assert len(chunks[0].sentences) == 1


def test_semantic_chunker_single_chunk_text(tokenizer, embedding_model):
    """Test that the SemanticChunker can handle text that fits in a single chunk."""
    chunker = SemanticChunker(
        tokenizer=tokenizer,
        embedding_model=embedding_model,
        max_chunk_size=512,
        similarity_threshold=0.5,
    )
    text = "Hello, how are you? I am doing well."
    chunks = chunker.chunk(text)

    assert len(chunks) == 1
    assert chunks[0].text == text
    assert len(chunks[0].sentences) == 2


def test_semantic_chunker_repr(tokenizer, embedding_model):
    """Test that the SemanticChunker has a string representation."""
    chunker = SemanticChunker(
        tokenizer=tokenizer,
        embedding_model=embedding_model,
        max_chunk_size=512,
        similarity_threshold=0.5,
    )

    expected = (
        "SemanticChunker(max_chunk_size=512, similarity_threshold=0.5, "
        "initial_sentences=1, sentence_mode='heuristic')"
    )
    assert repr(chunker) == expected


def test_semantic_chunker_similarity_threshold(tokenizer, embedding_model):
    """Test that the SemanticChunker respects similarity threshold."""
    chunker = SemanticChunker(
        tokenizer=tokenizer,
        embedding_model=embedding_model,
        max_chunk_size=512,
        similarity_threshold=0.9,  # High threshold should create more chunks
    )
    text = (
        "This is about cars. This is about planes. "
        "This is about trains. This is about boats."
    )
    chunks = chunker.chunk(text)

    # With high similarity threshold, we expect more chunks due to low similarity
    assert len(chunks) > 1


def test_semantic_chunker_percentile_mode(tokenizer, embedding_model, sample_text):
    """Test that the SemanticChunker works with percentile-based similarity."""
    chunker = SemanticChunker(
        tokenizer=tokenizer,
        embedding_model=embedding_model,
        max_chunk_size=512,
        similarity_percentile=50,  # Use median similarity as threshold
    )
    chunks = chunker.chunk(sample_text)

    assert len(chunks) > 0
    assert all([isinstance(chunk, SemanticChunk) for chunk in chunks])


def test_semantic_chunker_spacy_mode(tokenizer, embedding_model, sample_text):
    """Test that the SemanticChunker works with spaCy mode."""
    chunker = SemanticChunker(
        tokenizer=tokenizer,
        embedding_model=embedding_model,
        max_chunk_size=512,
        similarity_threshold=0.5,
        sentence_mode="spacy",
    )
    chunks = chunker.chunk(sample_text)

    assert len(chunks) > 0
    assert chunker.sentence_mode == "spacy"


def test_semantic_chunker_group_sentences_scaling(tokenizer, embedding_model):
    """Grouping cost per sentence must not grow with the group size.

    _group_sentences used to recompute the group's mean embedding over every
    member each time a sentence was accepted, making grouping quadratic in the
    number of sentences (about 4x per doubling). With the incremental update,
    the per-sentence cost is constant and doubling the input costs about 2x.
    """
    chunker = SemanticChunker(
        tokenizer=tokenizer,
        embedding_model=embedding_model,
        max_chunk_size=512,
        similarity_threshold=0.5,
    )

    def make_sentences(n, dim=64):
        rng = np.random.default_rng(0)
        return [
            SemanticSentence(
                text=f"Sentence {i}.",
                start_index=i * 10,
                end_index=i * 10 + 10,
                token_count=3,
                embedding=rng.standard_normal(dim).astype(np.float32),
            )
            for i in range(n)
        ]

    # Always accept: every sentence joins one group, the worst case for the
    # old recomputation.
    chunker._get_semantic_similarity = lambda e1, e2: 1.0

    timings = {}
    for n in (2000, 4000):
        sentences = make_sentences(n)
        start = time.perf_counter()
        groups = chunker._group_sentences(sentences)
        timings[n] = time.perf_counter() - start
        assert len(groups) == 1
        assert len(groups[0]) == n

    ratio = timings[4000] / timings[2000]
    # Linear scaling costs about 2x per doubling; quadratic costs about 4x.
    assert ratio < 4.0, (
        f"_group_sentences scaling looks quadratic: {timings[2000]:.3f}s at "
        f"N=2000, {timings[4000]:.3f}s at N=4000 (ratio {ratio:.2f})"
    )


if __name__ == "__main__":
    pytest.main()
