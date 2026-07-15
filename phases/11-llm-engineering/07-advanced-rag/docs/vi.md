# Advanced RAG (Chunking, Reranking, Hybrid Search)

> RAG cơ bản chỉ lấy ra top-k chunk giống nhất về mặt ngữ nghĩa. Cách này ổn với các câu hỏi đơn giản, nhưng thất bại với multi-hop reasoning, các query mơ hồ, và corpus lớn. Advanced RAG chính là khoảng cách giữa một demo chạy tốt trên 10 tài liệu và một hệ thống chạy tốt trên 10 triệu tài liệu.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 11, Lesson 06 (RAG)
**Thời gian:** ~90 phút
**Liên quan:** Phase 5 · 23 (Chunking Strategies for RAG) trình bày đầy đủ sáu thuật toán chunking, recursive, semantic, sentence, parent-document, late chunking, contextual retrieval, kèm benchmark từ Vectara/Anthropic. Bài này xây dựng tiếp trên nền đó: hybrid search, reranking, query transformation.

## Learning Objectives

- Triển khai các chiến lược chunking nâng cao (semantic, recursive, parent-child) giúp giữ nguyên cấu trúc và ngữ cảnh của tài liệu
- Xây dựng pipeline hybrid search kết hợp BM25 keyword matching với semantic vector search và cross-encoder reranker
- Áp dụng các kỹ thuật query transformation (HyDE, multi-query, step-back) để cải thiện retrieval với những câu hỏi mơ hồ hoặc phức tạp
- Chẩn đoán và sửa các lỗi thường gặp của RAG: lấy sai chunk, câu trả lời không nằm trong context, multi-hop reasoning bị đứt gãy

## The Problem

Bạn đã xây một pipeline RAG cơ bản ở Lesson 06. Nó hoạt động tốt với các câu hỏi đơn giản trên một corpus nhỏ. Giờ hãy thử các trường hợp sau:

**Query mơ hồ**: "Doanh thu quý trước là bao nhiêu?" Semantic search trả về các chunk nói về chiến lược doanh thu, dự phóng doanh thu, và suy nghĩ của CFO về tăng trưởng doanh thu. Tất cả đều giống nhau về ngữ nghĩa với từ "doanh thu" (revenue). Không chunk nào chứa con số thực sự. Chunk đúng ghi "$47.2M in Q3 2025" nhưng dùng từ "earnings" thay vì "revenue". Embedding model nghĩ rằng "revenue strategy" gần với query hơn là "Q3 earnings were $47.2M."

**Câu hỏi multi-hop**: "Team nào có mức cải thiện điểm hài lòng khách hàng cao nhất?" Câu này đòi hỏi phải tìm điểm hài lòng của từng team, so sánh chúng, rồi xác định giá trị lớn nhất. Không một chunk đơn lẻ nào chứa câu trả lời. Thông tin nằm rải rác trong các báo cáo của từng team.

**Vấn đề corpus lớn**: Bạn có 2 triệu chunk. Câu trả lời đúng nằm ở chunk #1,847,293. Top-5 retrieval của bạn lại lấy ra các chunk #14, #89,201, #1,200,000, #44, và #901,333. Gần nhau trong không gian embedding, nhưng không chunk nào chứa câu trả lời. Ở quy mô này, approximate nearest neighbor search tạo ra đủ sai số để đẩy các kết quả liên quan ra khỏi top-k.

RAG cơ bản thất bại vì độ tương đồng vector không đồng nghĩa với độ liên quan. Một chunk có thể giống về ngữ nghĩa với query mà vẫn không hữu ích để trả lời câu hỏi đó. Advanced RAG giải quyết vấn đề này bằng bốn kỹ thuật: hybrid search (thêm keyword matching), reranking (chấm điểm ứng viên kỹ hơn), query transformation (sửa query trước khi tìm kiếm), và chunking tốt hơn (lấy đúng độ chi tiết cần thiết).

## The Concept

### Hybrid Search: Semantic + Keyword

Semantic search (vector similarity) giỏi ở việc hiểu ý nghĩa. "How do I cancel my subscription?" khớp với "Steps to terminate your plan" dù hai câu không chung từ nào. Nhưng nó lại bỏ sót các match chính xác. "Error code E-4021" có thể không khớp với chunk chứa "E-4021" nếu embedding model coi đó là nhiễu.

Keyword search (BM25) thì ngược lại. Nó xuất sắc ở các match chính xác. "E-4021" khớp hoàn hảo. Nhưng "cancel my subscription" trả về zero kết quả nếu tài liệu viết là "terminate your plan."

Hybrid search chạy cả hai, rồi hợp nhất kết quả.

**BM25** (Best Matching 25) là thuật toán keyword search tiêu chuẩn. Nó đã là xương sống của các search engine từ những năm 1990. Công thức:

```
BM25(q, d) = sum over terms t in q:
    IDF(t) * (tf(t,d) * (k1 + 1)) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
```

Trong đó tf(t,d) là term frequency của t trong document d, IDF(t) là inverse document frequency, |d| là độ dài document, avgdl là độ dài trung bình của các document, k1 kiểm soát độ bão hòa của term frequency (mặc định 1.2), và b kiểm soát chuẩn hóa theo độ dài (mặc định 0.75).

Nói đơn giản: BM25 chấm điểm document cao hơn khi chúng chứa các term của query (đặc biệt là các term hiếm), nhưng với lợi ích giảm dần khi term lặp lại nhiều lần. Một document có từ "revenue" xuất hiện 50 lần không liên quan gấp 50 lần so với document chỉ có nó một lần.

### Reciprocal Rank Fusion (RRF)

Bạn có hai danh sách đã xếp hạng: một từ vector search, một từ BM25. Làm sao để kết hợp chúng? Reciprocal Rank Fusion là cách tiếp cận tiêu chuẩn.

```
RRF_score(d) = sum over rankings R:
    1 / (k + rank_R(d))
```

Trong đó k là một hằng số (thường là 60) giúp ngăn kết quả xếp hạng cao nhất chiếm ưu thế tuyệt đối.

Một document xếp #1 trong vector search và #5 trong BM25 sẽ nhận được: 1/(60+1) + 1/(60+5) = 0.0164 + 0.0154 = 0.0318

Một document xếp #3 trong vector search và #2 trong BM25 sẽ nhận được: 1/(60+3) + 1/(60+2) = 0.0159 + 0.0161 = 0.0320

RRF cân bằng tự nhiên hai tín hiệu này. Một document xếp hạng cao ở cả hai danh sách sẽ có điểm tốt nhất. Một document xếp #1 ở một danh sách nhưng vắng mặt ở danh sách còn lại sẽ nhận điểm ở mức trung bình. Cách này bền vững vì nó dùng rank (thứ hạng) chứ không phải raw score, nên sự khác biệt về phân phối điểm giữa hai hệ thống không thành vấn đề.

### Reranking

Retrieval (dù là vector, keyword, hay hybrid) nhanh nhưng thiếu chính xác. Nó dùng bi-encoder: query và mỗi document được embed độc lập với nhau, sau đó mới so sánh. Các embedding được tính một lần và cache lại. Cách này scale tốt tới hàng triệu document.

Reranking dùng cross-encoder: query và một document ứng viên được đưa cùng lúc vào một model, model này xuất ra một điểm relevance. Model nhìn thấy cả hai văn bản đồng thời nên có thể nắm bắt các tương tác chi tiết giữa chúng. Một cross-encoder có thể hiểu rằng "What were Q3 earnings?" rất liên quan tới chunk chứa "$47.2M in Q3" ngay cả khi bi-encoder bỏ lỡ mối liên hệ đó.

Đánh đổi ở đây: cross-encoder chậm hơn bi-encoder từ 100 đến 1000 lần vì chúng xử lý cặp query-document cùng lúc. Bạn không thể tính trước cross-encoder score cho một triệu document. Giải pháp: lấy về một tập ứng viên lớn hơn (top-50 từ hybrid search), rồi rerank bằng cross-encoder để có top-5 cuối cùng.

```mermaid
graph LR
    Q["Query"] --> H["Hybrid Search"]
    H --> C50["Top 50 candidates"]
    C50 --> RR["Cross-Encoder Reranker"]
    RR --> C5["Top 5 final results"]
    C5 --> P["Build prompt"]
    P --> LLM["Generate answer"]
```

Các reranking model phổ biến (bảng xếp hạng 2026):
- Cohere Rerank 3.5: managed API, đa ngôn ngữ, mức cải thiện recall tốt nhất trên corpus hỗn hợp
- Voyage rerank-2.5: managed API, độ trễ thấp nhất trong nhóm các lựa chọn hosted
- Jina-Reranker-v2 Multilingual: open-weight, hỗ trợ hơn 100 ngôn ngữ
- bge-reranker-v2-m3: open-weight, baseline mạnh
- cross-encoder/ms-marco-MiniLM-L-6-v2: open-weight, chạy được trên CPU để prototyping
- ColBERTv2 / Jina-ColBERT-v2: late-interaction multi-vector reranker, độ phức tạp O(tokens) chứ không phải O(docs) khi chấm điểm

### Query Transformation

Đôi khi vấn đề không nằm ở retrieval mà nằm ở chính bản thân query. "What was that thing about the new policy change?" là một search query tồi. Nó không chứa term cụ thể nào. Embedding của nó rất mơ hồ. Không hệ thống retrieval nào có thể tìm đúng tài liệu từ query này.

**Query rewriting**: diễn đạt lại query của người dùng thành một search query tốt hơn. Một LLM có thể làm việc này:

```
User: "What was that thing about the new policy change?"
Rewritten: "Recent policy changes and updates"
```

**HyDE (Hypothetical Document Embeddings)**: thay vì tìm kiếm bằng query, hãy sinh ra một câu trả lời giả định (hypothetical answer), embed nó, rồi tìm các tài liệu thực giống với nó.

```
Query: "What is the refund policy for enterprise?"
Hypothetical answer: "Enterprise customers are eligible for a full refund
within 60 days of purchase. Refunds are pro-rated based on the remaining
subscription period and processed within 5-7 business days."
```

Embed câu trả lời giả định này rồi tìm các tài liệu thực giống với nó. Trực giác ở đây là: câu trả lời giả định nằm gần câu trả lời thực trong không gian embedding hơn là câu hỏi gốc. Câu hỏi và câu trả lời có cấu trúc ngôn ngữ khác nhau. Bằng cách sinh ra một câu trả lời giả định, bạn bắc cầu khoảng cách giữa "question space" và "answer space" trong embedding.

HyDE thêm một lệnh gọi LLM trước khi retrieval. Điều này làm tăng độ trễ thêm 500-2000ms. Đáng để đánh đổi khi chất lượng retrieval kém với raw query.

### Parent-Child Chunking

Chunking tiêu chuẩn buộc bạn phải đánh đổi: chunk nhỏ để retrieval chính xác, chunk lớn để có đủ context. Parent-child chunking loại bỏ sự đánh đổi này.

Index các chunk nhỏ (128 token) để phục vụ retrieval. Khi một chunk nhỏ được lấy ra, trả về parent chunk (512 token) của nó cho prompt. Chunk nhỏ khớp chính xác với query. Parent chunk cung cấp đủ context để LLM sinh ra câu trả lời tốt.

```mermaid
graph TD
    P["Parent chunk (512 tokens)<br/>Full section about refund policy"]
    C1["Child chunk (128 tokens)<br/>Standard plan: 30-day refund"]
    C2["Child chunk (128 tokens)<br/>Enterprise: 60-day pro-rated"]
    C3["Child chunk (128 tokens)<br/>Processing time: 5-7 days"]
    C4["Child chunk (128 tokens)<br/>How to submit a request"]

    P --> C1
    P --> C2
    P --> C3
    P --> C4

    Q["Query: enterprise refund?"] -.->|"matches child"| C2
    C2 -.->|"return parent"| P
```

Query "enterprise refund?" khớp chính xác với child chunk C2. Nhưng prompt lại nhận được toàn bộ parent chunk P, bao gồm cả context xung quanh về thời gian xử lý và quy trình nộp yêu cầu.

### Metadata Filtering

Trước khi chạy vector search, hãy lọc corpus theo metadata: ngày tháng, nguồn, danh mục, tác giả, ngôn ngữ. Cách này thu hẹp không gian tìm kiếm và ngăn các kết quả không liên quan.

"What changed in the security policy last month?" chỉ nên tìm trong các tài liệu 30 ngày gần nhất thuộc danh mục security. Nếu không có metadata filtering, bạn sẽ tìm trên toàn bộ corpus và có thể lấy nhầm một tài liệu security từ 2 năm trước chỉ vì nó tình cờ giống về ngữ nghĩa.

Các hệ thống RAG production lưu metadata kèm theo mỗi chunk: tài liệu nguồn, ngày tạo, danh mục, tác giả, phiên bản. Các vector database hỗ trợ pre-filtering theo metadata trước khi chạy similarity search, điều này rất quan trọng đối với hiệu năng ở quy mô lớn.

### Evaluation

Bạn đã xây một hệ thống RAG. Làm sao biết nó hoạt động tốt? Ba metric:

**Retrieval relevance (Recall@k)**: với một tập câu hỏi test có sẵn tài liệu liên quan đã biết, bao nhiêu phần trăm tài liệu liên quan xuất hiện trong top-k kết quả? Nếu câu trả lời cho một câu hỏi nằm ở chunk #47, chunk #47 có xuất hiện trong top-5 không?

**Faithfulness**: câu trả lời được sinh ra có bám sát vào các tài liệu được lấy ra không? Nếu các chunk được lấy ra nói "60-day refund window" nhưng model lại nói "90-day refund window," đó là một lỗi faithfulness. Model đã bịa đặt (hallucinate) dù đã có context đúng.

**Answer correctness**: câu trả lời được sinh ra có khớp với câu trả lời mong đợi không? Đây là metric end-to-end. Nó kết hợp cả chất lượng retrieval lẫn chất lượng generation.

Một cách kiểm tra faithfulness đơn giản: lấy từng luận điểm trong câu trả lời được sinh ra và xác nhận nó xuất hiện (về mặt nội dung) trong các chunk đã lấy ra. Nếu câu trả lời chứa một sự kiện không nằm trong bất kỳ chunk nào đã lấy, khả năng cao đó là hallucination.

```mermaid
graph TD
    subgraph "Evaluation Framework"
        Q["Test questions<br/>+ expected answers<br/>+ relevant doc IDs"]
        Q --> Ret["Retrieval evaluation<br/>Recall@k: are right<br/>docs retrieved?"]
        Q --> Faith["Faithfulness evaluation<br/>Is answer grounded<br/>in retrieved docs?"]
        Q --> Correct["Correctness evaluation<br/>Does answer match<br/>expected answer?"]
    end
```

## Build It

### Step 1: BM25 Implementation

```python
import math
from collections import Counter

class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = []
        self.doc_lengths = []
        self.avg_dl = 0
        self.doc_freqs = {}
        self.n_docs = 0

    def index(self, documents):
        self.docs = documents
        self.n_docs = len(documents)
        self.doc_lengths = []
        self.doc_freqs = {}

        for doc in documents:
            words = doc.lower().split()
            self.doc_lengths.append(len(words))
            unique_words = set(words)
            for word in unique_words:
                self.doc_freqs[word] = self.doc_freqs.get(word, 0) + 1

        self.avg_dl = sum(self.doc_lengths) / self.n_docs if self.n_docs else 1

    def score(self, query, doc_idx):
        query_words = query.lower().split()
        doc_words = self.docs[doc_idx].lower().split()
        doc_len = self.doc_lengths[doc_idx]
        word_counts = Counter(doc_words)
        score = 0.0

        for term in query_words:
            if term not in word_counts:
                continue
            tf = word_counts[term]
            df = self.doc_freqs.get(term, 0)
            idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_dl)
            score += idf * numerator / denominator

        return score

    def search(self, query, top_k=10):
        scores = [(i, self.score(query, i)) for i in range(self.n_docs)]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
```

### Step 2: Reciprocal Rank Fusion

```python
def reciprocal_rank_fusion(ranked_lists, k=60):
    scores = {}
    for ranked_list in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked_list):
            if doc_id not in scores:
                scores[doc_id] = 0.0
            scores[doc_id] += 1.0 / (k + rank + 1)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused
```

### Step 3: Hybrid Search Pipeline

```python
def hybrid_search(query, chunks, vector_embeddings, vocab, idf, bm25_index, top_k=5, fusion_k=60):
    query_emb = tfidf_embed(query, vocab, idf)
    vector_results = search(query_emb, vector_embeddings, top_k=top_k * 3)
    bm25_results = bm25_index.search(query, top_k=top_k * 3)
    fused = reciprocal_rank_fusion([vector_results, bm25_results], k=fusion_k)
    return fused[:top_k]
```

### Step 4: Simple Reranker

Trong môi trường production, bạn sẽ dùng một cross-encoder model. Ở đây chúng ta xây một reranker chấm điểm mức độ liên quan giữa query và document bằng word overlap, term importance, và phrase matching.

```python
def rerank(query, candidates, chunks):
    query_words = set(query.lower().split())
    stop_words = {"the", "a", "an", "is", "are", "was", "were", "what", "how",
                  "why", "when", "where", "do", "does", "for", "of", "in", "to",
                  "and", "or", "on", "at", "by", "it", "its", "this", "that",
                  "with", "from", "be", "has", "have", "had", "not", "but"}
    query_terms = query_words - stop_words

    scored = []
    for doc_id, initial_score in candidates:
        chunk = chunks[doc_id].lower()
        chunk_words = set(chunk.split())

        term_overlap = len(query_terms & chunk_words)

        query_bigrams = set()
        q_list = [w for w in query.lower().split() if w not in stop_words]
        for i in range(len(q_list) - 1):
            query_bigrams.add(q_list[i] + " " + q_list[i + 1])
        bigram_matches = sum(1 for bg in query_bigrams if bg in chunk)

        position_boost = 0
        for term in query_terms:
            pos = chunk.find(term)
            if pos != -1 and pos < len(chunk) // 3:
                position_boost += 0.5

        rerank_score = (
            term_overlap * 1.0
            + bigram_matches * 2.0
            + position_boost
            + initial_score * 5.0
        )
        scored.append((doc_id, rerank_score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored
```

### Step 5: HyDE (Hypothetical Document Embeddings)

```python
def hyde_generate_hypothesis(query):
    templates = {
        "what": "The answer to '{query}' is as follows: Based on our documentation, {topic} involves specific policies and procedures that define how the process works.",
        "how": "To address '{query}': The process involves several steps. First, you need to initiate the request. Then, the system processes it according to the defined rules.",
        "default": "Regarding '{query}': Our records indicate specific details and policies related to this topic that provide a comprehensive answer."
    }
    query_lower = query.lower()
    if query_lower.startswith("what"):
        template = templates["what"]
    elif query_lower.startswith("how"):
        template = templates["how"]
    else:
        template = templates["default"]

    topic_words = [w for w in query.lower().split()
                   if w not in {"what", "is", "the", "how", "do", "does", "a", "an",
                                "for", "of", "to", "in", "on", "at", "by", "and", "or"}]
    topic = " ".join(topic_words) if topic_words else "this topic"

    return template.format(query=query, topic=topic)


def hyde_search(query, chunks, vector_embeddings, vocab, idf, top_k=5):
    hypothesis = hyde_generate_hypothesis(query)
    hypothesis_emb = tfidf_embed(hypothesis, vocab, idf)
    results = search(hypothesis_emb, vector_embeddings, top_k)
    return results, hypothesis
```

### Step 6: Parent-Child Chunking

```python
def create_parent_child_chunks(text, parent_size=200, child_size=50):
    words = text.split()
    parents = []
    children = []
    child_to_parent = {}

    parent_idx = 0
    start = 0
    while start < len(words):
        parent_end = min(start + parent_size, len(words))
        parent_text = " ".join(words[start:parent_end])
        parents.append(parent_text)

        child_start = start
        while child_start < parent_end:
            child_end = min(child_start + child_size, parent_end)
            child_text = " ".join(words[child_start:child_end])
            child_idx = len(children)
            children.append(child_text)
            child_to_parent[child_idx] = parent_idx
            child_start += child_size

        parent_idx += 1
        start += parent_size

    return parents, children, child_to_parent
```

### Step 7: Faithfulness Evaluation

```python
def evaluate_faithfulness(answer, retrieved_chunks):
    answer_sentences = [s.strip() for s in answer.split(".") if len(s.strip()) > 10]
    if not answer_sentences:
        return 1.0, []

    grounded = 0
    ungrounded = []
    context = " ".join(retrieved_chunks).lower()

    for sentence in answer_sentences:
        words = set(sentence.lower().split())
        stop_words = {"the", "a", "an", "is", "are", "was", "were", "and", "or",
                      "to", "of", "in", "for", "on", "at", "by", "it", "this", "that"}
        content_words = words - stop_words
        if not content_words:
            grounded += 1
            continue

        matched = sum(1 for w in content_words if w in context)
        ratio = matched / len(content_words) if content_words else 0

        if ratio >= 0.5:
            grounded += 1
        else:
            ungrounded.append(sentence)

    score = grounded / len(answer_sentences) if answer_sentences else 1.0
    return score, ungrounded


def evaluate_retrieval_recall(queries_with_relevant, retrieval_fn, k=5):
    total_recall = 0.0
    results = []

    for query, relevant_indices in queries_with_relevant:
        retrieved = retrieval_fn(query, k)
        retrieved_indices = set(idx for idx, _ in retrieved)
        relevant_set = set(relevant_indices)
        hits = len(retrieved_indices & relevant_set)
        recall = hits / len(relevant_set) if relevant_set else 1.0
        total_recall += recall
        results.append({
            "query": query,
            "recall": recall,
            "hits": hits,
            "total_relevant": len(relevant_set)
        })

    avg_recall = total_recall / len(queries_with_relevant) if queries_with_relevant else 0
    return avg_recall, results
```

## Use It

Với một cross-encoder thực sự để reranking:

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank_with_cross_encoder(query, candidates, chunks, top_k=5):
    pairs = [(query, chunks[doc_id]) for doc_id, _ in candidates]
    scores = reranker.predict(pairs)
    scored = list(zip([doc_id for doc_id, _ in candidates], scores))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]
```

Với managed reranker của Cohere:

```python
import cohere

co = cohere.Client()

def rerank_with_cohere(query, candidates, chunks, top_k=5):
    docs = [chunks[doc_id] for doc_id, _ in candidates]
    response = co.rerank(
        model="rerank-english-v3.0",
        query=query,
        documents=docs,
        top_n=top_k
    )
    return [(candidates[r.index][0], r.relevance_score) for r in response.results]
```

Với HyDE dùng LLM thực sự:

```python
import anthropic

client = anthropic.Anthropic()

def hyde_with_llm(query):
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=256,
        messages=[{
            "role": "user",
            "content": f"Write a short paragraph that would be a good answer to this question. Do not say you don't know. Just write what the answer would look like.\n\nQuestion: {query}"
        }]
    )
    return response.content[0].text
```

Với hybrid search cho production dùng Weaviate:

```python
import weaviate

client = weaviate.connect_to_local()

collection = client.collections.get("Documents")
response = collection.query.hybrid(
    query="enterprise refund policy",
    alpha=0.5,
    limit=10
)
```

Tham số alpha kiểm soát mức cân bằng: 0.0 = thuần keyword (BM25), 1.0 = thuần vector, 0.5 = trọng số ngang nhau. Hầu hết hệ thống production dùng alpha trong khoảng từ 0.3 đến 0.7.

## Ship It

Bài học này tạo ra:
- `outputs/prompt-advanced-rag-debugger.md` -- một prompt để chẩn đoán và sửa các vấn đề chất lượng của RAG
- `outputs/skill-advanced-rag.md` -- một skill để xây dựng RAG chuẩn production với hybrid search và reranking

## Exercises

1. So sánh BM25 với vector search và hybrid search trên các tài liệu mẫu. Với mỗi 5 test query, ghi lại phương pháp nào trả về chunk liên quan nhất ở vị trí #1. Hybrid search nên thắng ít nhất 3 trên 5 lần.

2. Triển khai một metadata filter. Thêm trường "category" cho mỗi tài liệu (security, billing, api, product). Trước khi chạy vector search, lọc chunk chỉ theo danh mục liên quan. Test với "What encryption is used?" và xác nhận nó chỉ tìm trong các chunk thuộc danh mục security.

3. Xây một pipeline HyDE hoàn chỉnh dùng hàm generate đơn giản từ Lesson 06. So sánh chất lượng retrieval (top-3 relevance) giữa direct query search và HyDE search trên toàn bộ 5 test query. HyDE nên cải thiện kết quả với các query mơ hồ.

4. Triển khai chiến lược parent-child chunking trên các tài liệu mẫu. Dùng child_size=30 và parent_size=100. Tìm kiếm bằng child chunk nhưng trả về parent chunk trong prompt. So sánh các câu trả lời được sinh ra với chunking tiêu chuẩn dùng chunk_size=50.

5. Tạo một bộ dữ liệu evaluation: 10 câu hỏi với chunk đáp án đã biết trước. Đo Recall@3, Recall@5, và Recall@10 cho (a) chỉ dùng vector search, (b) chỉ dùng BM25, (c) hybrid search, (d) hybrid + reranking. Vẽ biểu đồ kết quả và xác định nơi reranking giúp ích nhiều nhất.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| BM25 | "Keyword search" | Một thuật toán xếp hạng theo xác suất, chấm điểm document dựa trên term frequency, inverse document frequency, và chuẩn hóa theo độ dài document |
| Hybrid search | "Best of both worlds" | Chạy song song semantic (vector) search và keyword (BM25) search, rồi hợp nhất kết quả bằng rank fusion |
| Reciprocal Rank Fusion | "Merge ranked lists" | Kết hợp nhiều danh sách đã xếp hạng bằng cách cộng 1/(k + rank) cho mỗi document qua tất cả các danh sách |
| Reranking | "Second pass scoring" | Dùng một cross-encoder model đắt hơn để chấm điểm lại một tập ứng viên đã được retrieval ban đầu lấy ra |
| Cross-encoder | "Joint query-document model" | Một model nhận query và document làm một input duy nhất, sinh ra một điểm relevance; chính xác hơn bi-encoder nhưng quá chậm để tìm kiếm trên toàn bộ corpus |
| Bi-encoder | "Independent embedding model" | Một model embed query và document độc lập với nhau; nhanh vì các embedding được tính trước, nhưng kém chính xác hơn cross-encoder |
| HyDE | "Search with a fake answer" | Sinh ra một câu trả lời giả định cho query, embed nó, rồi tìm các tài liệu thực giống với nó |
| Parent-child chunking | "Small search, big context" | Index các chunk nhỏ để retrieval chính xác nhưng trả về parent chunk lớn hơn để cung cấp đủ context |
| Metadata filtering | "Narrow before searching" | Lọc tài liệu theo thuộc tính (ngày tháng, nguồn, danh mục) trước khi chạy vector search để thu hẹp không gian tìm kiếm |
| Faithfulness | "Did it stay grounded" | Câu trả lời được sinh ra có được hỗ trợ bởi các tài liệu đã lấy ra hay không, trái với việc bị bịa đặt từ dữ liệu huấn luyện của model |

## Further Reading

- Robertson & Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond" (2009) -- tài liệu tham khảo kinh điển cho BM25, giải thích nền tảng xác suất đằng sau công thức
- Cormack et al., "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods" (2009) -- bài báo gốc về RRF cho thấy nó vượt trội hơn các phương pháp fusion phức tạp hơn
- Gao et al., "Precise Zero-Shot Dense Retrieval without Relevance Labels" (2022) -- bài báo HyDE chứng minh rằng hypothetical document embeddings cải thiện retrieval mà không cần dữ liệu huấn luyện nào
- Nogueira & Cho, "Passage Re-ranking with BERT" (2019) -- cho thấy cross-encoder reranking đặt trên nền BM25 cải thiện đáng kể chất lượng retrieval
- [Khattab et al., "DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines" (2023)](https://arxiv.org/abs/2310.03714) -- coi việc xây dựng prompt và chọn weight như một bài toán tối ưu hóa trên các pipeline retrieval; đọc bài này để hiểu tư duy "program LLMs" thay vì "prompt LLMs."
- [Edge et al., "From Local to Global: A Graph RAG Approach to Query-Focused Summarization" (Microsoft Research 2024)](https://arxiv.org/abs/2404.16130) -- bài báo GraphRAG: trích xuất entity-relation kết hợp phát hiện cộng đồng Leiden để tóm tắt tập trung vào query; sự phân biệt giữa retrieval toàn cục và cục bộ.
- [Asai et al., "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection" (ICLR 2024)](https://arxiv.org/abs/2310.11511) -- RAG tự đánh giá với reflection token; ranh giới agentic vượt xa mô hình retrieve-rồi-generate tĩnh.
- [LangChain Query Construction blog](https://blog.langchain.dev/query-construction/) -- cách chuyển các query ngôn ngữ tự nhiên thành query database có cấu trúc (Text-to-SQL, Cypher) như một bước tiền xử lý trước retrieval.
