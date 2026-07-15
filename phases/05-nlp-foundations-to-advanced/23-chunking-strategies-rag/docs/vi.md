# Chunking Strategies for RAG

> Cấu hình chunking ảnh hưởng đến chất lượng retrieval không kém gì việc chọn embedding model (Vectara NAACL 2025). Chunking sai thì reranking giỏi đến đâu cũng không cứu được.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 5 · 14 (Information Retrieval), Phase 5 · 22 (Embedding Models)
**Time:** ~60 minutes

## The Problem

Bạn đưa một hợp đồng 50 trang vào hệ thống RAG. Người dùng hỏi: "Điều khoản chấm dứt hợp đồng là gì?" Retriever trả về trang bìa. Tại sao? Vì model được train trên các chunk 512 token, còn điều khoản chấm dứt hợp đồng nằm ở trang 20, bị cắt ngang bởi một page break, không có từ khóa local nào liên kết nó với câu hỏi.

Cách sửa không phải là "mua embedding model xịn hơn". Cách sửa là chunking. Kích thước bao nhiêu? Overlap thế nào? Cắt ở đâu? Có kèm context xung quanh không?

Các benchmark tháng 2/2026 cho kết quả khá bất ngờ:

- Nghiên cứu 2026 của Vectara: recursive chunking 512 token thắng semantic chunking với tỉ lệ 69% so với 54% độ chính xác.
- SPLADE + Mistral-8B trên bộ Natural Questions: overlap không mang lại lợi ích đo được nào.
- Context cliff: chất lượng câu trả lời giảm mạnh khi context vượt quá khoảng 2.500 token.

Câu trả lời "hiển nhiên" (semantic chunking, overlap 20%, 1000 token) thường sai. Bài học này xây dựng trực giác cho sáu chiến lược và cho biết khi nào nên dùng chiến lược nào.

## The Concept

![Six chunking strategies visualized on one passage](../assets/chunking.svg)

**Fixed chunking.** Cắt mỗi N ký tự hoặc N token. Baseline đơn giản nhất. Cắt ngang giữa câu. Nén tốt nhưng coherence kém.

**Recursive.** `RecursiveCharacterTextSplitter` của LangChain. Thử cắt theo `\n\n` trước, rồi `\n`, rồi `.`, rồi khoảng trắng. Fallback rất mượt. Đây là lựa chọn mặc định của năm 2026.

**Semantic.** Embed từng câu. Tính cosine similarity giữa các câu liền kề. Cắt ở nơi similarity giảm xuống dưới một ngưỡng (threshold). Giữ được sự nhất quán về chủ đề (topic coherence). Chậm hơn; đôi khi tạo ra các fragment cỡ 40 token, gây hại cho retrieval.

**Sentence.** Cắt theo ranh giới câu. Mỗi chunk là một câu hoặc một cửa sổ (window) gồm N câu. Cho kết quả tương đương semantic chunking cho đến khoảng 5k token, với chi phí thấp hơn nhiều.

**Parent-document.** Lưu các chunk con nhỏ để retrieval, *đồng thời* lưu chunk cha lớn hơn để lấy context. Retrieve theo chunk con; trả về chunk cha. Xuống cấp một cách "graceful": chunk con dù kém vẫn trả về chunk cha hợp lý.

**Late chunking (2024).** Embed toàn bộ document ở mức token trước, sau đó pool các token embedding lại thành chunk embedding. Giữ được context xuyên suốt các chunk (cross-chunk context). Hoạt động tốt với các embedder hỗ trợ long-context (BGE-M3, Jina v3). Tốn compute hơn.

**Contextual retrieval (Anthropic, 2024).** Thêm vào đầu mỗi chunk một đoạn tóm tắt do LLM sinh ra, mô tả vị trí của chunk đó trong document ("Chunk này thuộc mục 3.2 trong các điều khoản chấm dứt hợp đồng..."). Cải thiện retrieval 35-50% trong benchmark của chính Anthropic. Chi phí index cao.

### The rule that beats every default

Khớp kích thước chunk với loại query:

| Query type | Chunk size |
|------------|-----------|
| Factoid ("tên CEO là gì?") | 256-512 tokens |
| Analytical / multi-hop | 512-1024 tokens |
| Whole-section comprehension | 1024-2048 tokens |

Theo benchmark 2026 của NVIDIA. Chunk phải đủ lớn để chứa câu trả lời cùng context cục bộ, nhưng cũng đủ nhỏ để top-K của retriever tập trung vào câu trả lời thay vì nhiễu từ context thừa.

## Build It

### Step 1: fixed and recursive chunking

```python
def chunk_fixed(text, size=512, overlap=0):
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step)]


def chunk_recursive(text, size=512, seps=("\n\n", "\n", ". ", " ")):
    if len(text) <= size:
        return [text]
    for sep in seps:
        if sep not in text:
            continue
        parts = text.split(sep)
        chunks = []
        buf = ""
        for p in parts:
            if len(p) > size:
                if buf:
                    chunks.append(buf)
                    buf = ""
                chunks.extend(chunk_recursive(p, size=size, seps=seps[1:] or (" ",)))
                continue
            candidate = buf + sep + p if buf else p
            if len(candidate) <= size:
                buf = candidate
            else:
                if buf:
                    chunks.append(buf)
                buf = p
        if buf:
            chunks.append(buf)
        return [c for c in chunks if c.strip()]
    return chunk_fixed(text, size)
```

### Step 2: semantic chunking

```python
def chunk_semantic(text, encoder, threshold=0.6, min_chars=200, max_chars=2048):
    sentences = split_sentences(text)
    if not sentences:
        return []
    embs = encoder.encode(sentences, normalize_embeddings=True)
    chunks = [[sentences[0]]]
    for i in range(1, len(sentences)):
        sim = float(embs[i] @ embs[i - 1])
        current_len = sum(len(s) for s in chunks[-1])
        if sim < threshold and current_len >= min_chars:
            chunks.append([sentences[i]])
        else:
            chunks[-1].append(sentences[i])

    result = []
    for group in chunks:
        text_group = " ".join(group)
        if len(text_group) > max_chars:
            result.extend(chunk_recursive(text_group, size=max_chars))
        else:
            result.append(text_group)
    return result
```

Hãy tinh chỉnh `threshold` theo domain của bạn. Quá cao → tạo ra nhiều fragment vụn. Quá thấp → gộp thành một chunk khổng lồ duy nhất.

### Step 3: parent-document

```python
def chunk_parent_child(text, parent_size=2048, child_size=256):
    parents = chunk_recursive(text, size=parent_size)
    mapping = []
    for p_idx, parent in enumerate(parents):
        children = chunk_recursive(parent, size=child_size)
        for child in children:
            mapping.append({"child": child, "parent_idx": p_idx, "parent": parent})
    return mapping


def retrieve_parent(child_query, mapping, encoder, top_k=3):
    child_embs = encoder.encode([m["child"] for m in mapping], normalize_embeddings=True)
    q_emb = encoder.encode([child_query], normalize_embeddings=True)[0]
    scores = child_embs @ q_emb
    top = np.argsort(-scores)[:top_k]
    seen, parents = set(), []
    for i in top:
        if mapping[i]["parent_idx"] not in seen:
            parents.append(mapping[i]["parent"])
            seen.add(mapping[i]["parent_idx"])
    return parents
```

Điểm mấu chốt: phải dedupe (loại trùng) các parent. Nhiều chunk con có thể cùng trỏ về một chunk cha; nếu trả về hết sẽ lãng phí context.

### Step 4: contextual retrieval (Anthropic pattern)

```python
def contextualize_chunks(document, chunks, llm):
    context_prompts = [
        f"""<document>{document}</document>
Here is the chunk to situate: <chunk>{c}</chunk>
Write 50-100 words placing this chunk in the document's context."""
        for c in chunks
    ]
    contexts = llm.batch(context_prompts)
    return [f"{ctx}\n\n{c}" for ctx, c in zip(contexts, chunks)]
```

Đánh index các chunk đã được contextualize. Ở thời điểm query, retrieval sẽ hưởng lợi từ tín hiệu context bổ sung này.

### Step 5: evaluate

```python
def recall_at_k(queries, corpus_chunks, encoder, k=5):
    chunk_embs = encoder.encode(corpus_chunks, normalize_embeddings=True)
    hits = 0
    for q_text, gold_idxs in queries:
        q_emb = encoder.encode([q_text], normalize_embeddings=True)[0]
        top = np.argsort(-(chunk_embs @ q_emb))[:k]
        if any(i in gold_idxs for i in top):
            hits += 1
    return hits / len(queries)
```

Luôn phải benchmark. Chiến lược "tốt nhất" cho corpus của bạn có thể không giống với bất kỳ bài blog nào.

## Pitfalls

- **Chỉ đánh giá chunking trên factoid queries.** Multi-hop queries cho ra kết quả người thắng hoàn toàn khác. Hãy dùng một eval set được phân tầng theo loại query (query-type-stratified).
- **Semantic chunking không có kích thước tối thiểu.** Sinh ra các fragment 40 token gây hại cho retrieval. Luôn phải ép buộc `min_tokens`.
- **Overlap kiểu cargo cult.** Các nghiên cứu năm 2026 chỉ ra overlap thường không mang lại lợi ích gì mà lại tăng gấp đôi chi phí index. Phải đo đạc, đừng giả định.
- **Không ép buộc min/max.** Chunk 5 token hay 5000 token đều phá hỏng retrieval như nhau. Phải clamp (giới hạn).
- **Chunking xuyên document (cross-doc).** Không bao giờ để một chunk trải dài qua hai document. Luôn chunk theo từng document riêng, rồi mới gộp lại.

## Use It

Bộ công cụ chuẩn 2026:

| Situation | Strategy |
|-----------|----------|
| First build, unknown corpus | Recursive, 512 tokens, no overlap |
| Factoid QA | Recursive, 256-512 tokens |
| Analytical / multi-hop | Recursive, 512-1024 tokens + parent-document |
| Heavy cross-reference (contracts, papers) | Late chunking or contextual retrieval |
| Conversational / dialog corpus | Turn-level chunks + speaker metadata |
| Short utterances (tweets, reviews) | One document = one chunk |

Bắt đầu với recursive 512. Đo recall@5 trên một eval set 50 query. Từ đó mà tinh chỉnh dần.

## Ship It

Lưu thành `outputs/skill-chunker.md`:

```markdown
---
name: chunker
description: Pick a chunking strategy, size, and overlap for a given corpus and query distribution.
version: 1.0.0
phase: 5
lesson: 23
tags: [nlp, rag, chunking]
---

Given a corpus (document types, avg length, domain) and query distribution (factoid / analytical / multi-hop), output:

1. Strategy. Recursive / sentence / semantic / parent-document / late / contextual. Reason.
2. Chunk size. Token count. Reason tied to query type.
3. Overlap. Default 0; justify if >0.
4. Min/max enforcement. `min_tokens`, `max_tokens` guards.
5. Evaluation plan. Recall@5 on 50-query stratified eval set (factoid, analytical, multi-hop).

Refuse any chunking strategy without min/max chunk size enforcement. Refuse overlap above 20% without an ablation showing it helps. Flag semantic chunking recommendations without a min-token floor.
```

## Exercises

1. **Easy.** Chunk một document 20 trang bằng fixed(512, 0), recursive(512, 0), và recursive(512, 100). So sánh số lượng chunk và chất lượng ranh giới cắt (boundary quality).
2. **Medium.** Xây một eval set 30 query trên 5 document. Đo recall@5 cho recursive, semantic, và parent-document. Chiến lược nào thắng? Kết quả có khớp với các bài blog không?
3. **Hard.** Cài đặt contextual retrieval. Đo mức cải thiện MRR so với baseline recursive. Báo cáo chi phí index (số lần gọi LLM) so với mức tăng độ chính xác.

## Key Terms

| Term | What people say | What it actually means |
|------|-----------------|-----------------------|
| Chunk | Một mẩu của document | Đơn vị sub-document được embed, index, và retrieve. |
| Overlap | Vùng đệm an toàn | N token dùng chung giữa các chunk liền kề; thường vô dụng theo benchmark 2026. |
| Semantic chunking | Chunking thông minh | Cắt tại nơi độ tương đồng embedding giữa các câu liền kề giảm xuống. |
| Parent-document | Retrieval hai tầng | Retrieve chunk con nhỏ, trả về chunk cha lớn hơn. |
| Late chunking | Chunk sau khi embed | Embed toàn document ở mức token, rồi pool thành chunk vector. |
| Contextual retrieval | Chiêu của Anthropic | Đoạn tóm tắt do LLM sinh ra, được thêm vào đầu mỗi chunk trước khi index. |
| Context cliff | Bức tường 2500 token | Hiện tượng chất lượng giảm mạnh khi context RAG đạt khoảng 2,5k token (Jan 2026). |

## Further Reading

- [Yepes et al. / LangChain — Recursive Character Splitting docs](https://python.langchain.com/docs/how_to/recursive_text_splitter/) — lựa chọn mặc định trong production.
- [Vectara (2024, NAACL 2025). Chunking configurations analysis](https://arxiv.org/abs/2410.13070) — chunking quan trọng không kém gì việc chọn embedding.
- [Jina AI — Late Chunking in Long-Context Embedding Models (2024)](https://jina.ai/news/late-chunking-in-long-context-embedding-models/) — bài báo gốc về late chunking.
- [Anthropic — Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) — cải thiện retrieval 35-50% nhờ tiền tố context do LLM sinh ra.
- [NVIDIA 2026 chunk-size benchmark — Premai summary](https://blog.premai.io/rag-chunking-strategies-the-2026-benchmark-guide/) — kích thước chunk theo loại query.
