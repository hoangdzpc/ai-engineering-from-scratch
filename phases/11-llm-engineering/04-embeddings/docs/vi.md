# Embeddings và Biểu Diễn Vector

> Văn bản là thứ rời rạc. Toán học là thứ liên tục. Mỗi khi bạn yêu cầu một LLM tìm các tài liệu "tương tự", so sánh ý nghĩa, hay tìm kiếm vượt ra ngoài từ khóa, bạn đang dựa vào một cây cầu nối hai thế giới này. Cây cầu đó chính là embedding. Nếu bạn không hiểu embedding, bạn không thực sự hiểu AI hiện đại, bạn chỉ đang sử dụng nó mà thôi.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 11, Lesson 01 (Prompt Engineering)
**Thời gian:** ~75 phút
**Liên quan:** Phase 5 · 22 (Embedding Models Deep Dive) trình bày dense vs sparse vs multi-vector, Matryoshka truncation, và lựa chọn model theo từng trục tiêu chí. Bài học này tập trung vào pipeline sản xuất thực tế (vector DB, HNSW, toán học về similarity). Hãy đọc Phase 5 · 22 trước khi chọn model.

## Mục Tiêu Học Tập

- Tạo text embedding bằng các API provider và các model mã nguồn mở, và tính cosine similarity giữa chúng
- Giải thích vì sao embedding giải quyết được vấn đề vocabulary mismatch (bất khớp từ vựng) mà keyword search không xử lý được
- Xây dựng một semantic search index có thể truy xuất tài liệu theo ý nghĩa thay vì khớp từ khóa chính xác
- Đánh giá chất lượng embedding bằng các benchmark retrieval (precision@k, recall) và chọn đúng embedding model cho tác vụ của bạn

## Vấn Đề

Bạn có 10.000 ticket hỗ trợ khách hàng. Một khách hàng viết "my payment didn't go through" (thanh toán của tôi không thực hiện được). Bạn cần tìm các ticket tương tự trong quá khứ. Keyword search sẽ tìm các ticket chứa từ "payment" và "didn't go through". Nó bỏ sót "transaction failed" (giao dịch thất bại), "charge was declined" (khoản phí bị từ chối), và "billing error" (lỗi thanh toán). Những ticket này mô tả chính xác cùng một vấn đề nhưng bằng những từ ngữ hoàn toàn khác nhau.

Đây chính là vấn đề vocabulary mismatch. Ngôn ngữ con người có hàng chục cách để diễn đạt cùng một ý. Keyword search coi mỗi từ là một ký hiệu độc lập không mang ý nghĩa gì. Nó không thể biết rằng "declined" và "didn't go through" cùng nói về một khái niệm.

Bạn cần một cách biểu diễn văn bản trong đó ý nghĩa, chứ không phải cách viết, quyết định độ tương đồng. Bạn cần một cách đặt "my payment didn't go through" và "transaction was declined" gần nhau trong một không gian toán học nào đó, đồng thời đẩy "my payment arrived on time" (thanh toán của tôi đã đến đúng hạn) ra xa, dù nó có chung từ "payment".

Cách biểu diễn đó chính là embedding.

## Khái Niệm

### Embedding Là Gì?

Embedding là một vector dày đặc (dense) gồm các số thực dấu phẩy động, biểu diễn ý nghĩa của văn bản. Từ "dense" ở đây rất quan trọng, mỗi chiều đều mang thông tin, khác với các biểu diễn thưa (sparse) như bag-of-words hay TF-IDF, nơi phần lớn các chiều bằng 0.

"The cat sat on the mat" trở thành một thứ giống như `[0.023, -0.041, 0.087, ..., 0.012]`, một danh sách gồm 768 đến 3072 số tùy theo model. Những con số này mã hóa ý nghĩa. Bạn không bao giờ xem trực tiếp chúng. Bạn chỉ so sánh chúng với nhau.

### Bước Đột Phá Word2Vec

Năm 2013, Tomas Mikolov cùng các cộng sự tại Google công bố Word2Vec. Ý tưởng cốt lõi: huấn luyện một mạng neural để dự đoán một từ từ các từ lân cận (hoặc dự đoán các từ lân cận từ một từ), và trọng số của hidden layer trở thành các vector biểu diễn mang ý nghĩa.

Kết quả nổi tiếng:

```
king - man + woman = queen
```

Phép toán vector trên các word embedding nắm bắt được các mối quan hệ ngữ nghĩa. Hướng đi từ "man" đến "woman" gần như trùng với hướng đi từ "king" đến "queen". Đây là thời điểm cả ngành nhận ra rằng hình học có thể mã hóa ý nghĩa.

Word2Vec tạo ra các vector 300 chiều. Mỗi từ chỉ có một vector duy nhất bất kể ngữ cảnh. "Bank" trong "river bank" (bờ sông) và "bank account" (tài khoản ngân hàng) có cùng một embedding. Hạn chế này đã thúc đẩy cả thập kỷ nghiên cứu tiếp theo.

### Từ Từ Đơn Đến Câu

Word embedding biểu diễn từng token đơn lẻ. Các hệ thống trong thực tế cần embed cả câu, đoạn văn, hoặc tài liệu. Bốn cách tiếp cận đã xuất hiện:

**Averaging (lấy trung bình)**: lấy trung bình của tất cả vector từ trong câu. Rẻ, mất mát thông tin, nhưng lại khá tốt với văn bản ngắn. Mất hoàn toàn thứ tự từ, "dog bites man" và "man bites dog" sẽ có embedding giống hệt nhau.

**CLS token**: các model transformer (BERT, 2018) xuất ra một embedding token [CLS] đặc biệt đại diện cho toàn bộ input. Tốt hơn averaging nhưng token [CLS] vốn được huấn luyện cho tác vụ next-sentence prediction (dự đoán câu tiếp theo), không phải cho similarity.

**Contrastive learning**: huấn luyện model một cách tường minh để kéo các cặp tương tự lại gần nhau và đẩy các cặp không tương tự ra xa. Sentence-BERT (Reimers & Gurevych, 2019) dùng cách tiếp cận này và trở thành nền tảng cho các embedding model hiện đại. Với "How do I reset my password?" và "I need to change my password", model học được rằng hai câu này nên có vector gần như giống hệt nhau.

**Instruction-tuned embeddings**: cách tiếp cận mới nhất. Các model như E5 và GTE nhận một task prefix ("search_query:", "search_document:") để báo cho model biết cần tạo loại embedding nào. Nhờ đó một model duy nhất có thể phục vụ nhiều tác vụ.

```mermaid
graph LR
    subgraph "2013: Word2Vec"
        W1["king"] --> V1["[0.2, -0.1, ...]"]
        W2["queen"] --> V2["[0.3, -0.2, ...]"]
    end

    subgraph "2019: Sentence-BERT"
        S1["How do I reset my password?"] --> E1["[0.04, 0.12, ...]"]
        S2["I need to change my password"] --> E2["[0.05, 0.11, ...]"]
    end

    subgraph "2024: Instruction-Tuned"
        I1["search_query: password reset"] --> T1["[0.08, 0.09, ...]"]
        I2["search_document: To reset your password, click..."] --> T2["[0.07, 0.10, ...]"]
    end
```

### Các Embedding Model Hiện Đại

Thị trường hiện đã ổn định quanh một số lựa chọn cấp độ sản xuất (điểm MTEB tính đến đầu năm 2026, MTEB v2):

| Model | Provider | Số chiều | MTEB | Context | Chi phí / 1M token |
|-------|----------|-----------|------|---------|------------------|
| Gemini Embedding 2 | Google | 3072 (Matryoshka) | 67.7 (retrieval) | 8192 | $0.15 |
| embed-v4 | Cohere | 1024 (Matryoshka) | 65.2 | 128K | $0.12 |
| voyage-4 | Voyage AI | 1024/2048 (Matryoshka) | 66.8 | 32K | $0.12 |
| text-embedding-3-large | OpenAI | 3072 (Matryoshka) | 64.6 | 8192 | $0.13 |
| text-embedding-3-small | OpenAI | 1536 (Matryoshka) | 62.3 | 8192 | $0.02 |
| BGE-M3 | BAAI | 1024 (dense+sparse+ColBERT) | 63.0 multilingual | 8192 | Open-weight |
| Qwen3-Embedding | Alibaba | 4096 (Matryoshka) | 66.9 | 32K | Open-weight |
| Nomic-embed-v2 | Nomic | 768 (Matryoshka) | 63.1 | 8192 | Open-weight |

MTEB (Massive Text Embedding Benchmark) v2 bao phủ hơn 100 tác vụ trải rộng retrieval, classification, clustering, reranking, và summarization. Điểm càng cao càng tốt. Đến năm 2026, các model open-weight (Qwen3-Embedding, BGE-M3) đã bắt kịp hoặc vượt qua các model đóng (closed, hosted) trên hầu hết các trục đánh giá. Gemini Embedding 2 dẫn đầu ở retrieval thuần túy; Voyage/Cohere dẫn đầu ở các lĩnh vực chuyên biệt (tài chính, luật, code). Luôn benchmark trên chính các truy vấn của bạn trước khi quyết định.

### Các Độ Đo Similarity

Với hai vector embedding, có ba cách đo mức độ tương đồng giữa chúng:

**Cosine similarity**: cosine của góc giữa hai vector. Nằm trong khoảng từ -1 (ngược hướng hoàn toàn) đến 1 (cùng hướng hoàn toàn). Bỏ qua độ lớn (magnitude), một câu 10 từ và một tài liệu 500 từ vẫn có thể đạt điểm 1.0 nếu chúng cùng hướng. Đây là lựa chọn mặc định cho 90% các use case.

```
cosine_sim(a, b) = dot(a, b) / (||a|| * ||b||)
```

**Dot product (tích vô hướng)**: tích vô hướng thô của hai vector. Giống hệt cosine similarity khi các vector đã được chuẩn hóa (unit length). Tính nhanh hơn. Embedding của OpenAI đã được chuẩn hóa sẵn, nên dot product và cosine cho ra cùng một thứ hạng kết quả.

```
dot(a, b) = sum(a_i * b_i)
```

**Euclidean (L2) distance**: khoảng cách đường thẳng trong không gian vector. Càng nhỏ càng tương đồng. Nhạy cảm với sự khác biệt về độ lớn. Dùng khi vị trí tuyệt đối trong không gian có ý nghĩa, chứ không chỉ hướng đi.

```
L2(a, b) = sqrt(sum((a_i - b_i)^2))
```

Khi nào nên dùng độ đo nào:

| Độ đo | Dùng khi | Tránh khi |
|--------|----------|-----------|
| Cosine similarity | So sánh các văn bản có độ dài khác nhau; hầu hết các tác vụ retrieval | Độ lớn (magnitude) mang thông tin |
| Dot product | Embedding đã được chuẩn hóa sẵn; cần tốc độ tối đa | Các vector có độ lớn khác nhau nhiều |
| Euclidean distance | Clustering; các bài toán tìm láng giềng gần nhất trong không gian | So sánh các tài liệu có độ dài chênh lệch rất lớn |

### Vector Database và HNSW

Một phép tìm kiếm similarity brute-force so sánh truy vấn với từng vector đã lưu trữ. Với 1 triệu vector 1536 chiều, đó là 1,5 tỷ phép nhân-cộng cho mỗi truy vấn. Quá chậm.

Vector database giải quyết vấn đề này bằng các thuật toán Approximate Nearest Neighbor (ANN, láng giềng gần đúng). Thuật toán thống trị là HNSW (Hierarchical Navigable Small World):

1. Xây dựng một đồ thị nhiều lớp gồm các vector
2. Các lớp trên cùng thưa thớt, chứa các kết nối tầm xa giữa các cụm ở xa nhau
3. Các lớp dưới cùng dày đặc, chứa các kết nối chi tiết giữa các vector gần nhau
4. Tìm kiếm bắt đầu từ lớp trên cùng, đi xuống dần một cách tham lam (greedy) để tinh chỉnh kết quả
5. Trả về kết quả top-k gần đúng trong thời gian O(log n) thay vì O(n)

HNSW đánh đổi một chút mất mát độ chính xác (thường là 95-99% recall) để lấy tốc độ nhanh vượt trội. Ở 10 triệu vector, brute force mất vài giây. HNSW chỉ mất vài mili giây.

```mermaid
graph TD
    subgraph "HNSW Layers"
        L2["Layer 2 (sparse)"] -->|"long jumps"| L1["Layer 1 (medium)"]
        L1 -->|"shorter jumps"| L0["Layer 0 (dense, all vectors)"]
    end

    Q["Query vector"] -->|"enter at top"| L2
    L0 -->|"nearest neighbors"| R["Top-k results"]
```

Các lựa chọn dùng trong sản xuất:

| Database | Loại | Phù hợp nhất cho | Quy mô tối đa |
|----------|------|----------|-----------|
| Pinecone | Managed SaaS | Sản xuất zero-ops | Hàng tỷ |
| Weaviate | Mã nguồn mở | Tự host, hybrid search | 100M+ |
| Qdrant | Mã nguồn mở | Hiệu năng cao, filtering | 100M+ |
| ChromaDB | Embedded | Prototyping, dev cục bộ | 1M |
| pgvector | Postgres extension | Đã dùng sẵn Postgres | 10M |
| FAISS | Library | Chạy in-process, nghiên cứu | 1B+ |

### Các Chiến Lược Chunking

Tài liệu thường quá dài để embed thành một vector duy nhất. Một PDF 50 trang bao phủ hàng chục chủ đề, embedding của nó trở thành một bản trung bình của mọi thứ, không giống bất kỳ điều gì cụ thể. Bạn cần chia tài liệu thành các chunk (đoạn nhỏ) rồi embed từng chunk.

**Fixed-size chunking (chunk kích thước cố định)**: chia sau mỗi N token, với M token chồng lấn (overlap). Đơn giản và dễ dự đoán. Hoạt động tốt khi tài liệu không có cấu trúc rõ ràng. Một chunk 512 token với 50 token overlap: chunk 1 là token 0-511, chunk 2 là token 462-973.

**Sentence-based chunking (chunk theo câu)**: chia tại ranh giới câu, gom các câu lại cho đến khi đạt giới hạn token. Mỗi chunk chứa ít nhất một câu hoàn chỉnh. Tốt hơn fixed-size vì bạn không bao giờ cắt đôi một ý đang diễn đạt.

**Recursive chunking (chunk đệ quy)**: thử chia ở ranh giới lớn nhất trước (tiêu đề phần/section). Nếu vẫn còn quá lớn, thử ranh giới đoạn văn. Rồi đến ranh giới câu. Rồi đến giới hạn ký tự. Đây chính là `RecursiveCharacterTextSplitter` của LangChain, hoạt động tốt với các corpus có định dạng hỗn hợp.

**Semantic chunking (chunk theo ngữ nghĩa)**: embed từng câu, rồi gom các câu liên tiếp có embedding tương đồng nhau lại. Khi độ tương đồng embedding rơi xuống dưới một ngưỡng, bắt đầu một chunk mới. Tốn kém (đòi hỏi embed từng câu riêng lẻ) nhưng cho ra các chunk mạch lạc nhất.

| Chiến lược | Độ phức tạp | Chất lượng | Phù hợp nhất cho |
|----------|-----------|---------|----------|
| Fixed-size | Thấp | Khá | Văn bản không có cấu trúc, log |
| Sentence-based | Thấp | Tốt | Bài viết, email |
| Recursive | Trung bình | Tốt | Markdown, HTML, tài liệu hỗn hợp |
| Semantic | Cao | Tốt nhất | Chất lượng retrieval quan trọng |

Điểm cân bằng tốt nhất cho hầu hết hệ thống: chunk 256-512 token với 50 token overlap.

### Bi-Encoder So Với Cross-Encoder

Bi-encoder embed truy vấn và tài liệu một cách độc lập, rồi so sánh vector. Nhanh, bạn chỉ cần embed truy vấn một lần và so sánh với các embedding tài liệu đã tính sẵn từ trước. Đây là cách bạn dùng cho retrieval.

Cross-encoder nhận truy vấn và một tài liệu như một input duy nhất, rồi xuất ra một điểm relevance (mức độ liên quan). Chậm, vì nó phải xử lý từng cặp truy vấn-tài liệu qua toàn bộ model. Nhưng chính xác hơn nhiều vì nó có thể attend qua lại giữa các token của truy vấn và tài liệu cùng lúc.

Mẫu hình dùng trong sản xuất: bi-encoder truy xuất top-100 ứng viên, cross-encoder rerank (xếp hạng lại) chúng xuống còn top-10. Đây là pipeline retrieve-then-rerank.

```mermaid
graph LR
    Q["Query"] --> BE["Bi-Encoder: embed query"]
    BE --> VS["Vector search: top 100"]
    VS --> CE["Cross-Encoder: rerank"]
    CE --> R["Top 10 results"]
```

Các model reranking: Cohere Rerank 3.5 ($2 mỗi 1000 truy vấn), BGE-reranker-v2 (miễn phí, mã nguồn mở), Jina Reranker v2 (miễn phí, mã nguồn mở).

### Matryoshka Embeddings

Embedding truyền thống mang tính tất cả-hoặc-không-gì. Một vector 1536 chiều dùng đủ 1536 số thực. Bạn không thể cắt xuống còn 256 chiều mà không phải huấn luyện lại.

Matryoshka Representation Learning (Kusupati và cộng sự, 2022) khắc phục điều này. Model được huấn luyện sao cho N chiều đầu tiên nắm giữ những thông tin quan trọng nhất, giống như một con búp bê Nga lồng nhau (nesting doll). Cắt một embedding Matryoshka 1536 chiều xuống còn 256 chiều sẽ mất một phần độ chính xác nhưng vẫn dùng được.

text-embedding-3-small và text-embedding-3-large của OpenAI hỗ trợ cắt Matryoshka thông qua tham số `dimensions`. Yêu cầu 256 chiều thay vì 1536 giúp giảm dung lượng lưu trữ 6 lần, với mức mất độ chính xác chỉ khoảng 3-5% trên các benchmark MTEB.

### Binary Quantization

Một embedding 1536 chiều lưu dưới dạng float32 chiếm 6.144 byte. Nhân với 10 triệu tài liệu: 61 GB chỉ riêng cho vector.

Binary quantization chuyển mỗi số thực thành một bit duy nhất: giá trị dương thành 1, giá trị âm thành 0. Dung lượng lưu trữ giảm từ 6.144 byte xuống còn 192 byte, giảm 32 lần. Similarity được tính bằng Hamming distance (đếm số bit khác nhau), thứ mà CPU có thể thực hiện chỉ trong một lệnh.

Mức mất độ chính xác vào khoảng 5-10% recall retrieval. Mẫu hình thường gặp: dùng binary quantization cho vòng tìm kiếm đầu tiên trên hàng triệu vector, sau đó rescore (chấm điểm lại) top-1000 bằng vector độ chính xác đầy đủ. Cách này giúp bạn đạt được hơn 95% độ chính xác so với full-precision, trong khi chỉ tốn 1/32 bộ nhớ.

```figure
cosine-similarity
```

## Thực Hành

Chúng ta sẽ xây một semantic search engine từ đầu. Không dùng vector database. Không dùng embedding API bên ngoài. Chỉ dùng Python thuần với numpy cho phần toán học.

### Bước 1: Text Chunking

```python
def chunk_text(text, chunk_size=200, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def chunk_by_sentences(text, max_chunk_tokens=200):
    sentences = text.replace("\n", " ").split(".")
    sentences = [s.strip() + "." for s in sentences if s.strip()]
    chunks = []
    current_chunk = []
    current_length = 0
    for sentence in sentences:
        sentence_length = len(sentence.split())
        if current_length + sentence_length > max_chunk_tokens and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_length = 0
        current_chunk.append(sentence)
        current_length += sentence_length
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks
```

### Bước 2: Xây Dựng Embedding Từ Đầu

Chúng ta triển khai một dense embedding đơn giản dùng TF-IDF với chuẩn hóa L2. Đây không phải là một neural embedding, nhưng nó tuân theo cùng một hợp đồng (contract): văn bản vào, vector kích thước cố định ra, các văn bản tương tự sẽ cho ra các vector tương tự.

```python
import math
import numpy as np
from collections import Counter

class SimpleEmbedder:
    def __init__(self):
        self.vocab = []
        self.idf = []
        self.word_to_idx = {}

    def fit(self, documents):
        vocab_set = set()
        for doc in documents:
            vocab_set.update(doc.lower().split())
        self.vocab = sorted(vocab_set)
        self.word_to_idx = {w: i for i, w in enumerate(self.vocab)}
        n = len(documents)
        self.idf = np.zeros(len(self.vocab))
        for i, word in enumerate(self.vocab):
            doc_count = sum(1 for doc in documents if word in doc.lower().split())
            self.idf[i] = math.log((n + 1) / (doc_count + 1)) + 1

    def embed(self, text):
        words = text.lower().split()
        count = Counter(words)
        total = len(words) if words else 1
        vec = np.zeros(len(self.vocab))
        for word, freq in count.items():
            if word in self.word_to_idx:
                tf = freq / total
                vec[self.word_to_idx[word]] = tf * self.idf[self.word_to_idx[word]]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec
```

### Bước 3: Các Hàm Similarity

```python
def cosine_similarity(a, b):
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def dot_product(a, b):
    return float(np.dot(a, b))


def euclidean_distance(a, b):
    return float(np.linalg.norm(a - b))
```

### Bước 4: Vector Index Với Brute-Force Search

```python
class VectorIndex:
    def __init__(self):
        self.vectors = []
        self.texts = []
        self.metadata = []

    def add(self, vector, text, meta=None):
        self.vectors.append(vector)
        self.texts.append(text)
        self.metadata.append(meta or {})

    def search(self, query_vector, top_k=5, metric="cosine"):
        scores = []
        for i, vec in enumerate(self.vectors):
            if metric == "cosine":
                score = cosine_similarity(query_vector, vec)
            elif metric == "dot":
                score = dot_product(query_vector, vec)
            elif metric == "euclidean":
                score = -euclidean_distance(query_vector, vec)
            else:
                raise ValueError(f"Unknown metric: {metric}")
            scores.append((i, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in scores[:top_k]:
            results.append({
                "text": self.texts[idx],
                "score": score,
                "metadata": self.metadata[idx],
                "index": idx
            })
        return results

    def size(self):
        return len(self.vectors)
```

### Bước 5: Semantic Search Engine

```python
class SemanticSearchEngine:
    def __init__(self, chunk_size=200, overlap=50):
        self.embedder = SimpleEmbedder()
        self.index = VectorIndex()
        self.chunk_size = chunk_size
        self.overlap = overlap

    def index_documents(self, documents, source_names=None):
        all_chunks = []
        all_sources = []
        for i, doc in enumerate(documents):
            chunks = chunk_text(doc, self.chunk_size, self.overlap)
            all_chunks.extend(chunks)
            name = source_names[i] if source_names else f"doc_{i}"
            all_sources.extend([name] * len(chunks))
        self.embedder.fit(all_chunks)
        for chunk, source in zip(all_chunks, all_sources):
            vec = self.embedder.embed(chunk)
            self.index.add(vec, chunk, {"source": source})
        return len(all_chunks)

    def search(self, query, top_k=5, metric="cosine"):
        query_vec = self.embedder.embed(query)
        return self.index.search(query_vec, top_k, metric)

    def search_with_scores(self, query, top_k=5):
        results = self.search(query, top_k)
        return [
            {
                "text": r["text"][:200],
                "source": r["metadata"].get("source", "unknown"),
                "score": round(r["score"], 4)
            }
            for r in results
        ]
```

### Bước 6: So Sánh Các Độ Đo Similarity

```python
def compare_metrics(engine, query, top_k=3):
    results = {}
    for metric in ["cosine", "dot", "euclidean"]:
        hits = engine.search(query, top_k=top_k, metric=metric)
        results[metric] = [
            {"score": round(h["score"], 4), "preview": h["text"][:80]}
            for h in hits
        ]
    return results
```

## Ứng Dụng

Với một embedding API dùng trong sản xuất, kiến trúc vẫn giữ nguyên. Chỉ có phần embedder thay đổi:

```python
from openai import OpenAI

client = OpenAI()

def openai_embed(texts, model="text-embedding-3-small", dimensions=None):
    kwargs = {"model": model, "input": texts}
    if dimensions:
        kwargs["dimensions"] = dimensions
    response = client.embeddings.create(**kwargs)
    return [item.embedding for item in response.data]
```

Cắt Matryoshka với OpenAI, cùng một model, ít chiều hơn, lưu trữ ít hơn:

```python
full = openai_embed(["semantic search query"], dimensions=1536)
compact = openai_embed(["semantic search query"], dimensions=256)
```

Vector 256 chiều dùng ít hơn 6 lần dung lượng lưu trữ. Với 10 triệu tài liệu, đó là 10 GB so với 61 GB. Mức mất độ chính xác vào khoảng 3-5% trên các benchmark tiêu chuẩn.

Với reranking bằng Cohere:

```python
import cohere

co = cohere.ClientV2()

results = co.rerank(
    model="rerank-v3.5",
    query="What is the refund policy?",
    documents=["Full refund within 30 days...", "No refunds after 90 days..."],
    top_n=3
)
```

Với embedding cục bộ, không phụ thuộc API:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
embeddings = model.encode(["semantic search query", "another document"])
```

Class VectorIndex trong phần build của chúng ta hoạt động được với bất kỳ lựa chọn nào ở trên. Chỉ cần đổi hàm embedding, giữ nguyên logic search.

## Đóng Gói

Bài học này tạo ra:
- `outputs/prompt-embedding-advisor.md`, một prompt để chọn embedding model và chiến lược phù hợp cho các use case cụ thể
- `outputs/skill-embedding-patterns.md`, một skill dạy agent cách dùng embedding hiệu quả trong sản xuất

## Bài Tập

1. **So sánh độ đo**: chạy cùng 5 truy vấn trên bộ tài liệu mẫu bằng cosine similarity, dot product, và euclidean distance. Ghi lại top-3 kết quả cho mỗi độ đo. Với những truy vấn nào thì các độ đo cho kết quả khác nhau? Vì sao?

2. **Thí nghiệm về kích thước chunk**: index bộ tài liệu mẫu với chunk size 50, 100, 200, và 500 từ. Với mỗi kích thước, chạy 5 truy vấn và ghi lại điểm similarity top-1. Vẽ biểu đồ mối quan hệ giữa kích thước chunk và chất lượng retrieval. Tìm điểm mà tại đó chunk lớn hơn bắt đầu làm giảm chất lượng.

3. **Mô phỏng Matryoshka**: xây dựng một SimpleEmbedder tạo ra vector 500 chiều. Cắt xuống còn 50, 100, 200, và 500 chiều. Đo mức độ suy giảm recall retrieval ở mỗi lần cắt. Bài tập này mô phỏng hành vi Matryoshka mà không cần đến kỹ thuật huấn luyện thật sự.

4. **Binary quantization**: lấy các embedding từ search engine, chuyển chúng sang dạng binary (1 nếu dương, 0 nếu âm), và triển khai tìm kiếm bằng Hamming distance. So sánh top-10 kết quả với cosine similarity full-precision. Đo phần trăm trùng lặp.

5. **Chunking theo câu**: thay fixed-size chunking bằng `chunk_by_sentences`. Chạy lại cùng các truy vấn và so sánh điểm retrieval. Việc tôn trọng ranh giới câu có cải thiện kết quả không?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Embedding | "Chuyển văn bản thành số" | Một vector dày đặc trong đó độ gần về mặt hình học mã hóa độ tương đồng ngữ nghĩa |
| Word2Vec | "Embedding nguyên thủy" | Model năm 2013 học các word vector bằng cách dự đoán các từ ngữ cảnh; chứng minh rằng phép toán vector mã hóa được ý nghĩa |
| Cosine similarity | "Hai vector giống nhau đến mức nào" | Cosine của góc giữa các vector; 1 = cùng hướng hoàn toàn, 0 = vuông góc, -1 = ngược hướng hoàn toàn |
| HNSW | "Tìm kiếm vector nhanh" | Đồ thị Hierarchical Navigable Small World, cấu trúc nhiều lớp cho phép tìm kiếm láng giềng gần nhất gần đúng với thời gian O(log n) |
| Bi-encoder | "Embed riêng, so sánh nhanh" | Mã hóa truy vấn và tài liệu độc lập thành vector; cho phép tính trước và truy xuất nhanh |
| Cross-encoder | "Reranker chậm nhưng chính xác" | Xử lý cặp truy vấn-tài liệu cùng nhau qua toàn bộ model; độ chính xác cao hơn, không tính trước được |
| Matryoshka embeddings | "Vector có thể cắt bớt" | Embedding được huấn luyện sao cho N chiều đầu tiên nắm giữ thông tin quan trọng nhất, cho phép lưu trữ với kích thước thay đổi được |
| Binary quantization | "Embedding 1-bit" | Chuyển vector số thực sang dạng nhị phân (chỉ giữ bit dấu) để giảm 32 lần dung lượng lưu trữ, dùng Hamming distance để tìm kiếm |
| Chunking | "Chia tài liệu để embed" | Chia tài liệu thành các đoạn 256-512 token để mỗi đoạn có thể được embed và truy xuất độc lập |
| Vector database | "Công cụ tìm kiếm cho embedding" | Kho dữ liệu tối ưu cho việc lưu trữ vector và thực hiện tìm kiếm láng giềng gần nhất gần đúng ở quy mô lớn |
| Contrastive learning | "Huấn luyện bằng cách so sánh" | Cách tiếp cận huấn luyện kéo embedding của các cặp tương tự lại gần nhau và đẩy embedding của các cặp không tương tự ra xa nhau |
| MTEB | "Benchmark embedding" | Massive Text Embedding Benchmark, 56 bộ dữ liệu trên 8 tác vụ; chuẩn để so sánh các embedding model |

## Đọc Thêm

- Mikolov và cộng sự, "Efficient Estimation of Word Representations in Vector Space" (2013), bài báo Word2Vec đã khởi đầu cuộc cách mạng embedding với phép tương tự king-queen
- Reimers & Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks" (2019), cách huấn luyện bi-encoder cho similarity ở cấp độ câu, nền tảng của các embedding model hiện đại
- Kusupati và cộng sự, "Matryoshka Representation Learning" (2022), kỹ thuật đứng sau các embedding có số chiều thay đổi được mà OpenAI áp dụng cho text-embedding-3
- Malkov & Yashunin, "Efficient and Robust Approximate Nearest Neighbor using Hierarchical Navigable Small World Graphs" (2018), bài báo HNSW, thuật toán đứng sau hầu hết các hệ thống vector search trong sản xuất
- OpenAI Embeddings Guide (platform.openai.com/docs/guides/embeddings), tài liệu tham khảo thực tế cho các model text-embedding-3 bao gồm cả giảm chiều Matryoshka
- MTEB Leaderboard (huggingface.co/spaces/mteb/leaderboard), bảng xếp hạng benchmark trực tiếp so sánh mọi embedding model trên các tác vụ và ngôn ngữ khác nhau
- [Muennighoff và cộng sự, "MTEB: Massive Text Embedding Benchmark" (EACL 2023)](https://arxiv.org/abs/2210.07316), benchmark định nghĩa 8 nhóm tác vụ (classification, clustering, pair classification, reranking, retrieval, STS, summarization, bitext mining) mà bảng xếp hạng báo cáo; nên đọc trước khi tin vào bất kỳ điểm MTEB đơn lẻ nào.
- [Tài liệu Sentence Transformers](https://www.sbert.net/), tài liệu tham khảo chuẩn cho bi-encoder so với cross-encoder, các chiến lược pooling, và pipeline RAG ingest-split-embed-store mà bài học này triển khai.
