"""Build a Local Top-K Retriever.

A maintenance assistant searches a supplied equipment manual. Complete only:
1. validate_chunk_config
2. make_chunks
3. build_retriever

The Document type, deterministic embedder, local vector store, factory, manual,
and Groq-backed answer layer are supplied. Evaluation is local and makes no
provider or network call.

Required behavior:
- chunk_size and k are positive non-boolean integers.
- overlap is a non-boolean integer from 0 through chunk_size - 1.
- Invalid values raise InvalidChunkConfigError.
- Empty text returns an empty list.
- Split text with a sliding character window of chunk_size and advance by chunk_size - overlap. Preserve exact characters.
- Every Document includes metadata {"source": source, "chunk_index": index}.
- Chunk indexes start at zero and follow source order.
- build_retriever passes the chunks and exact injected embedder to the supplied factory, then returns store.as_retriever(search_kwargs={"k": k}).

Not required: downloading models, vector mathematics, hosted databases, model calls during evaluation, a user interface, or deployment.
"""

from __future__ import annotations

from collections.abc import Sequence

from utils.retrieval import Document


class InvalidChunkConfigError(ValueError):
    pass


def validate_chunk_config(chunk_size: int, overlap: int, k: int) -> None:
    # TODO 1: Require positive non-boolean integers for chunk_size and k.
    # Require overlap to be a non-boolean integer from 0 to chunk_size - 1.
    # Raise InvalidChunkConfigError for every invalid combination.
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <=0:
        raise InvalidChunkConfigError("chunk_size must be a positive non-boolean integer")
    
    if not isinstance(k, int) or isinstance(k, bool) or k <=0:
        raise InvalidChunkConfigError("k must be a positive non-boolean integer")

    if not isinstance(overlap, int) or isinstance(overlap, bool):
        raise InvalidChunkConfigError("overlap must be a non-boolean integer")

    if overlap < 0 or overlap >= chunk_size:
        raise InvalidChunkConfigError("overlap must be between 0 and chunk_size - 1")


def make_chunks(text: str, source: str, chunk_size: int, overlap: int) -> list[Document]:
    # TODO 2: Return [] for empty text. Otherwise use character windows of
    # chunk_size and advance by chunk_size - overlap. Preserve exact text and
    # attach {"source": source, "chunk_index": index} in source order.
    if not text:
        return []
    
    documents=[]
    chunk_index=0
    previous_chunk = None

    step = chunk_size - overlap

    chunk_index = 0
    for start in range(0, len(text), step):
        chunk_text= text[start:start+chunk_size]

        if not chunk_text:
            break
        if len(chunk_text)< chunk_size and previous_chunk:
            if chunk_text == previous_chunk[-len(chunk_text):]:
                break
        documents.append(Document(page_content=chunk_text, metadata= {"source": source, "chunk_index":chunk_index}))
        previous_chunk= chunk_text
        chunk_index += 1
    return documents


def build_retriever(chunks: Sequence[Document], embedder, vector_store_factory, k: int):
    # TODO 3: Pass the supplied chunks and the exact embedder object to
    # vector_store_factory, then return store.as_retriever with
    # search_kwargs={"k": k}.

    store = vector_store_factory(chunks, embedder)
    return store.as_retriever(search_kwargs={"k": k})
    
