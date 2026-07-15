# Information Retrieval and Search (Truy xuất thông tin và tìm kiếm)

> BM25 chính xác nhưng dễ vỡ. Dense (truy xuất dày đặc) trải rộng lưới nhưng bỏ lỡ từ khóa. Hybrid (kết hợp) là mặc định của năm 2026. Mọi thứ còn lại chỉ là tinh chỉnh.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 5 · 02 (BoW + TF-IDF), Phase 5 · 04 (GloVe, FastText, Subword)
**Thời gian:** ~75 phút

## Vấn đề

Người dùng gõ "chuyện gì xảy ra nếu ai đó nói dối để lấy tiền" và mong tìm được điều luật thực sự bao quát chuyện đó: "Section 420 IPC". Một tìm kiếm theo từ khóa (keyword search) sẽ bỏ lỡ hoàn toàn (không có từ vựng chung). Một tìm kiếm ngữ nghĩa (semantic search) cũng bỏ lỡ nếu embeddings không được huấn luyện trên văn bản pháp lý. Tìm kiếm thực tế phải xử lý được cả hai trường hợp.

IR (Information Retrieval, truy xuất thông tin) là pipeline nằm bên dưới mọi hệ thống RAG, mọi thanh tìm kiếm, mọi chức năng tra cứu mờ (fuzzy lookup) của trang tài liệu. Kiến trúc năm 2026 hoạt động tốt trong production không phải là một phương pháp đơn lẻ. Đó là một chuỗi các phương pháp bổ trợ lẫn nhau, mỗi phương pháp bắt lấy những lỗi mà phương pháp trước bỏ sót.

Bài học này xây dựng từng phần và chỉ rõ mỗi phần bắt được lỗi gì.

## Khái niệm

![Hybrid retrieval: BM25 + dense + RRF + cross-encoder rerank](../assets/retrieval.svg)

Bốn lớp. Chọn những lớp bạn cần.

1. **Sparse retrieval (BM25).** Nhanh, chính xác với các khớp chính xác (exact match), tệ về mặt ngữ nghĩa. Chạy trên một inverted index. Dưới 10ms mỗi truy vấn với hàng triệu tài liệu. Giúp bạn tìm đúng tham chiếu điều luật, mã sản phẩm, thông báo lỗi, thực thể có tên (named entity).
2. **Dense retrieval.** Encode query và tài liệu thành vector. Tìm kiếm lân cận gần nhất (nearest neighbor search). Bắt được các cách diễn đạt lại (paraphrase) và độ tương đồng ngữ nghĩa. Bỏ lỡ các khớp từ khóa chính xác chỉ khác nhau một ký tự. 50-200ms mỗi truy vấn với FAISS hoặc một vector DB.
3. **Fusion (hợp nhất).** Gộp các danh sách xếp hạng từ sparse và dense. Reciprocal Rank Fusion (RRF) là lựa chọn mặc định dễ dàng vì nó bỏ qua điểm số thô (vốn nằm ở các thang đo khác nhau) và chỉ dùng vị trí xếp hạng. Weighted fusion (hợp nhất có trọng số) là một lựa chọn khi bạn biết một tín hiệu chiếm ưu thế trong lĩnh vực của mình.
4. **Cross-encoder rerank.** Lấy top-30 từ fusion. Chạy một cross-encoder (query + document cùng nhau, chấm điểm từng cặp). Giữ lại top-5. Cross-encoder chậm hơn bi-encoder trên mỗi cặp nhưng chính xác hơn nhiều. Bạn khấu hao chi phí này bằng cách chỉ chạy nó trên top-30.

Truy xuất ba chiều (three-way, BM25 + dense + learned-sparse như SPLADE) vượt trội hơn hai chiều (two-way) trong các benchmark năm 2026 nhưng cần hạ tầng cho các learned-sparse index. Với hầu hết các team, two-way cộng với cross-encoder rerank là điểm cân bằng tối ưu (sweet spot).

## Xây dựng

### Bước 1: BM25 từ đầu

```python
import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        if not corpus:
            raise ValueError("corpus must not be empty")
        self.corpus = [tokenize(d) for d in corpus]
        self.k1 = k1
        self.b = b
        self.n_docs = len(self.corpus)
        self.avg_dl = sum(len(d) for d in self.corpus) / self.n_docs
        self.df = Counter()
        for doc in self.corpus:
            for term in set(doc):
                self.df[term] += 1

    def idf(self, term):
        n = self.df.get(term, 0)
        return math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5))

    def score(self, query, doc_idx):
        q_tokens = tokenize(query)
        doc = self.corpus[doc_idx]
        dl = len(doc)
        freq = Counter(doc)
        score = 0.0
        for term in q_tokens:
            f = freq.get(term, 0)
            if f == 0:
                continue
            numerator = f * (self.k1 + 1)
            denominator = f + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
            score += self.idf(term) * numerator / denominator
        return score

    def rank(self, query, top_k=10):
        scored = [(self.score(query, i), i) for i in range(self.n_docs)]
        scored.sort(reverse=True)
        return scored[:top_k]
```

Hai tham số đáng lưu ý. `k1=1.5` kiểm soát độ bão hòa tần suất từ (term-frequency saturation); giá trị càng cao thì càng đặt trọng số lớn hơn cho việc lặp lại từ. `b=0.75` kiểm soát việc chuẩn hóa độ dài (length normalization); 0 nghĩa là bỏ qua độ dài tài liệu, 1 nghĩa là chuẩn hóa hoàn toàn. Các giá trị mặc định này là khuyến nghị của Robertson từ bài báo gốc và hiếm khi cần tinh chỉnh.

### Bước 2: dense retrieval với bi-encoder

```python
from sentence_transformers import SentenceTransformer
import numpy as np


def build_dense_index(corpus, model_id="sentence-transformers/all-MiniLM-L6-v2"):
    encoder = SentenceTransformer(model_id)
    embeddings = encoder.encode(corpus, normalize_embeddings=True)
    return encoder, embeddings


def dense_search(encoder, embeddings, query, top_k=10):
    q_emb = encoder.encode([query], normalize_embeddings=True)
    sims = (embeddings @ q_emb.T).flatten()
    order = np.argsort(-sims)[:top_k]
    return [(float(sims[i]), int(i)) for i in order]
```

Chuẩn hóa L2 (L2-normalize) các embeddings để dot product tương đương với cosine. `all-MiniLM-L6-v2` có 384 chiều, nhanh, và đủ mạnh cho hầu hết các bài toán retrieval tiếng Anh. Với công việc đa ngôn ngữ, dùng `paraphrase-multilingual-MiniLM-L12-v2`. Để có độ chính xác cao nhất, dùng `bge-large-en-v1.5` hoặc `e5-large-v2`.

### Bước 3: Reciprocal Rank Fusion

```python
def reciprocal_rank_fusion(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, (_, doc_idx) in enumerate(ranking):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(score, doc_idx) for doc_idx, score in fused]
```

Hằng số `k=60` xuất phát từ bài báo gốc về RRF. `k` càng cao thì càng làm phẳng đóng góp của chênh lệch thứ hạng; `k` càng thấp thì các thứ hạng cao càng chiếm ưu thế. 60 là giá trị mặc định đã công bố và hiếm khi cần tinh chỉnh.

### Bước 4: hybrid search + rerank

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def hybrid_search(query, bm25, encoder, dense_embeddings, corpus, top_k=5, pool_size=30, reranker=reranker):
    sparse_ranking = bm25.rank(query, top_k=pool_size)
    dense_ranking = dense_search(encoder, dense_embeddings, query, top_k=pool_size)
    fused = reciprocal_rank_fusion([sparse_ranking, dense_ranking])[:pool_size]

    pairs = [(query, corpus[doc_idx]) for _, doc_idx in fused]
    scores = reranker.predict(pairs)
    reranked = sorted(zip(scores, [doc_idx for _, doc_idx in fused]), reverse=True)
    return reranked[:top_k]
```

Ba giai đoạn kết hợp lại. BM25 tìm các khớp từ vựng (lexical match). Dense tìm các khớp ngữ nghĩa. RRF gộp hai bảng xếp hạng mà không cần hiệu chỉnh điểm số (score calibration). Cross-encoder chấm lại điểm cho top-30 bằng cách xét query và document cùng nhau, bắt được mức độ liên quan tinh vi (fine-grained relevance) mà bi-encoder đã bỏ lỡ. Giữ lại top-5.

### Bước 5: đánh giá

| Chỉ số | Ý nghĩa |
|--------|---------|
| Recall@k | Trong số các query mà tài liệu đúng tồn tại, tần suất tài liệu đó nằm trong top-k là bao nhiêu? |
| MRR (Mean Reciprocal Rank) | Trung bình của 1/rank của tài liệu liên quan đầu tiên. |
| nDCG@k | Tính đến các mức độ liên quan (relevance gradation), không chỉ là nhị phân liên quan/không liên quan. |

Đối với RAG nói riêng, **Recall@k** của retriever là con số quan trọng nhất. Reader (bộ đọc) không thể trả lời nếu đoạn văn bản đúng không nằm trong tập kết quả được truy xuất.

Mẹo debug: với các query bị lỗi, so sánh (diff) bảng xếp hạng sparse và dense. Nếu một bên tìm được tài liệu đúng còn bên kia thì không, bạn đang gặp vấn đề lệch từ vựng (vocabulary mismatch, cách sửa: bổ sung nửa còn thiếu) hoặc mơ hồ ngữ nghĩa (semantic ambiguity, cách sửa: embeddings tốt hơn hoặc dùng reranker).

## Ứng dụng

Stack năm 2026:

| Quy mô | Stack |
|-------|-------|
| 1k-100k tài liệu | BM25 in-memory + embeddings `all-MiniLM-L6-v2` + RRF. Không cần DB riêng. |
| 100k-10M tài liệu | FAISS hoặc pgvector cho dense + Elasticsearch / OpenSearch cho BM25. Chạy song song. |
| 10M+ tài liệu | Qdrant / Weaviate / Vespa / Milvus có hỗ trợ hybrid. Cross-encoder rerank trên top-30. |
| Biên chất lượng tốt nhất | Ba chiều (BM25 + dense + SPLADE) + rerank theo late-interaction của ColBERT |

Dù bạn chọn stack nào, hãy dành ngân sách cho việc đánh giá. Benchmark recall của retrieval trước khi benchmark độ chính xác end-to-end của RAG. Một reader không thể sửa được cái mà retriever đã bỏ lỡ.

### Những bài học đắt giá từ RAG production năm 2026

- **80% các lỗi RAG bắt nguồn từ ingestion (nạp dữ liệu) và chunking (chia đoạn), không phải từ model.** Các team dành nhiều tuần hoán đổi LLM và tinh chỉnh prompt trong khi retrieval âm thầm trả về sai ngữ cảnh cứ mỗi ba query lại một lần. Hãy sửa chunking trước.
- **Chiến lược chunking quan trọng hơn kích thước chunk.** Chia theo kích thước cố định (fixed-size split) làm vỡ các bảng, code, và các heading lồng nhau. Chunking theo câu (sentence-aware) là mặc định; chunking theo ngữ nghĩa hoặc dùng LLM sẽ đáng công với tài liệu kỹ thuật và sổ tay sản phẩm.
- **Parent-doc pattern.** Truy xuất các chunk "con" nhỏ để đạt độ chính xác cao. Khi nhiều chunk con từ cùng một phần "cha" xuất hiện, hoán đổi sang khối cha (parent block) để giữ ngữ cảnh. Cách này liên tục nâng cao chất lượng câu trả lời mà không cần huấn luyện lại.
- **k_rerank=3 thường là tối ưu.** Mỗi chunk thêm vào sau mốc đó chỉ làm tăng chi phí token và độ trễ sinh (generation latency) mà không nâng cao chất lượng câu trả lời. Nếu k=8 vẫn tốt hơn k=3 với bạn, thì reranker đang hoạt động dưới mức kỳ vọng.
- **HyDE / query expansion (mở rộng truy vấn).** Sinh một câu trả lời giả định (hypothetical answer) từ query, embed câu đó, rồi truy xuất. Bắc cầu khoảng cách về cách diễn đạt giữa các câu hỏi ngắn và các tài liệu dài. Cải thiện độ chính xác miễn phí mà không cần huấn luyện.
- **Ngân sách ngữ cảnh (context budget) dưới 8K token.** Nếu liên tục chạm mốc đó thì ngưỡng của reranker đang quá lỏng.
- **Ghi phiên bản (version) mọi thứ.** Prompt, quy tắc chunking, embedding model, reranker. Bất kỳ sự trôi dạt (drift) nào cũng âm thầm phá vỡ chất lượng câu trả lời. CI gate dựa trên độ trung thực (faithfulness), độ chính xác ngữ cảnh (context precision), và tỷ lệ câu hỏi không trả lời được sẽ chặn các thoái hóa (regression) trước khi người dùng thấy chúng.
- **Truy xuất ba chiều (BM25 + dense + learned-sparse như SPLADE) vượt trội hơn hai chiều** trong các benchmark năm 2026, đặc biệt với các query pha trộn danh từ riêng (proper noun) và ngữ nghĩa. Triển khai nó khi hạ tầng hỗ trợ được các index SPLADE.

Thiết kế retrieval đúng đắn giảm ảo giác (hallucination) 70-90% theo các số liệu đo lường ngành năm 2026. Phần lớn cải thiện hiệu năng RAG đến từ retrieval tốt hơn, không phải từ fine-tuning model.

## Triển khai

Lưu thành `outputs/skill-retrieval-picker.md`:

```markdown
---
name: retrieval-picker
description: Pick a retrieval stack for a given corpus and query pattern.
version: 1.0.0
phase: 5
lesson: 14
tags: [nlp, retrieval, rag, search]
---

Given requirements (corpus size, query pattern, latency budget, quality bar, infra constraints), output:

1. Stack. BM25 only, dense only, hybrid (BM25 + dense + RRF), hybrid + cross-encoder rerank, or three-way (BM25 + dense + learned-sparse).
2. Dense encoder. Name the specific model. Match to language(s), domain, and context length.
3. Reranker. Name the specific cross-encoder model if used. Flag that rerank adds 30-100ms latency on top-30.
4. Evaluation plan. Recall@10 is the primary retriever metric. MRR for multi-answer. Baseline first, incremental improvements measured against it.

Refuse to recommend dense-only for corpora with named entities, error codes, or product SKUs unless the user has evidence dense handles exact matches. Refuse to skip reranking for high-stakes retrieval (legal, medical) where the final top-5 decides the user's answer.
```

## Bài tập

1. **Dễ.** Triển khai `hybrid_search` ở trên với một corpus 500 tài liệu. Kiểm thử với 20 query. So sánh recall tại 5 giữa BM25-only, dense-only, và hybrid.
2. **Trung bình.** Thêm phần tính MRR. Với mỗi query kiểm thử có tài liệu đúng đã biết, tìm thứ hạng của tài liệu đúng đó trong các bảng xếp hạng BM25, dense, và hybrid. Báo cáo MRR cho từng loại.
3. **Khó.** Fine-tune một dense encoder trên lĩnh vực của bạn bằng MultipleNegativesRankingLoss (Sentence Transformers). Xây dựng một tập huấn luyện từ 500 cặp query-tài liệu. So sánh recall trước và sau khi fine-tune.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| BM25 | Tìm kiếm từ khóa | Okapi BM25. Chấm điểm tài liệu dựa trên tần suất từ, IDF, và độ dài. |
| Dense retrieval | Vector search | Encode query + tài liệu thành vector, tìm các lân cận gần nhất. |
| Bi-encoder | Embedding model | Encode query và tài liệu độc lập với nhau. Nhanh tại thời điểm truy vấn. |
| Cross-encoder | Reranker model | Encode query + tài liệu cùng nhau. Chậm nhưng chính xác. |
| RRF | Rank fusion | Kết hợp hai bảng xếp hạng bằng cách cộng dồn `1/(k + rank)`. |
| Recall@k | Chỉ số retrieval | Tỷ lệ query mà tài liệu liên quan nằm trong top-k. |

## Đọc thêm

- [Robertson and Zaragoza (2009). The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf), phần trình bày BM25 kinh điển nhất.
- [Karpukhin et al. (2020). Dense Passage Retrieval for Open-Domain QA](https://arxiv.org/abs/2004.04906), DPR, bi-encoder kinh điển.
- [Formal et al. (2021). SPLADE: Sparse Lexical and Expansion Model](https://arxiv.org/abs/2107.05720), retriever learned-sparse thu hẹp khoảng cách với dense.
- [Cormack, Clarke, Büttcher (2009). Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf), bài báo về RRF.
- [Khattab and Zaharia (2020). ColBERT: Efficient and Effective Passage Search](https://arxiv.org/abs/2004.12832), retrieval late-interaction.
