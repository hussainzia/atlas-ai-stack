# Atlas Capstone 2: RAG Pipeline with Hybrid Search

The Atlas RAG pipeline answers questions over a document collection with grounded answers and verified citations. All of its generation calls go through the Atlas LLM gateway.

## Chunking

Documents are split along markdown headings, then packed into chunks of about 160 words with a one-sentence overlap. Each chunk carries a contextual header with its document title and heading path, which helps retrieval for short chunks that never mention their subject.

## Hybrid retrieval

Retrieval runs two searches in parallel. Dense vector search finds chunks with similar meaning, and BM25 keyword search finds exact terms such as names, acronyms and error codes that embeddings often miss. The two ranked lists are merged with reciprocal rank fusion (RRF), which adds 1/(k + rank) for each list. RRF is robust because it ignores the raw score scales, which differ wildly between cosine similarity and BM25. The fused candidates are then reranked. The default reranker blends fused rank, query-term coverage, phrase matches and title matches, and a cross-encoder reranker can be swapped in.

## Vector stores

Vectors live in an in-memory store by default or in Qdrant for production. Embeddings come from a local hashing embedder (offline and free) or from the gateway's embedding route. If the gateway fails over to a different embedding model, the pipeline refuses rather than silently mixing incompatible vectors.

## Citation verification

The model must cite every sentence with markers such as [1]. After generation, every sentence is checked against the chunks it cites using lexical support scoring over content words and bigrams. Sentences are marked supported, unsupported or uncited, and the response reports a grounded ratio. In strict mode, unsupported sentences are removed before the answer is returned. This catches the common failure where a model attaches a citation to a claim that the source never makes.
