# RAG (Retrieval-Augmented Generation)

> LLM của bạn biết mọi thứ tính đến thời điểm training cutoff. Nó không biết gì về tài liệu công ty bạn, codebase của bạn, hay biên bản cuộc họp tuần trước. RAG giải quyết vấn đề này bằng cách truy xuất các tài liệu liên quan rồi nhồi chúng vào prompt. Đây là pattern được triển khai nhiều nhất trong AI production. Nếu bạn chỉ xây một thứ duy nhất từ khóa học này, hãy xây một RAG pipeline.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 10 (LLMs from Scratch), Phase 11 Lesson 01-05
**Thời gian:** ~90 phút
**Liên quan:** Phase 5 · 23 (Chunking Strategies for RAG) để biết sáu thuật toán chunking và khi nào nên dùng cái nào. Phase 5 · 22 (Embedding Models Deep Dive) để chọn embedder phù hợp. Phase 11 · 07 (Advanced RAG) để tìm hiểu hybrid search, reranking, và query transformation.

## Mục Tiêu Học Tập

- Xây dựng một RAG pipeline hoàn chỉnh: load tài liệu, chunking, embedding, lưu trữ vector, truy xuất, và generation
- Triển khai semantic search bằng một vector database (ChromaDB, FAISS, hoặc Pinecone) với indexing đúng cách
- Giải thích vì sao RAG được ưu tiên hơn fine-tuning cho các ứng dụng cần bám sát kiến thức (chi phí, độ mới, khả năng truy vết nguồn)
- Đánh giá chất lượng RAG bằng các metric truy xuất (precision, recall) và metric generation (faithfulness, relevance)

## Vấn Đề

Bạn xây một chatbot cho công ty mình. Một khách hàng hỏi "Chính sách hoàn tiền cho gói doanh nghiệp là gì?" LLM trả lời bằng một câu trả lời chung chung về chính sách hoàn tiền SaaS điển hình. Chính sách thực tế, nằm sâu trong một wiki nội bộ dài 200 trang, ghi rõ khách hàng doanh nghiệp được hoàn tiền theo tỷ lệ trong vòng 60 ngày. LLM chưa từng thấy tài liệu này. Nó không thể biết những gì nó chưa được huấn luyện.

Fine-tuning là một giải pháp. Lấy LLM, huấn luyện nó trên tài liệu nội bộ của bạn, rồi deploy model đã cập nhật. Cách này có hiệu quả nhưng lại có những vấn đề nghiêm trọng. Fine-tuning tốn hàng nghìn đô la tiền compute. Model trở nên lỗi thời ngay khi một tài liệu thay đổi. Bạn không có cách nào biết model đã lấy thông tin từ nguồn nào. Và nếu công ty mua lại một dòng sản phẩm khác vào tháng sau, bạn lại phải fine-tune lần nữa.

RAG là giải pháp còn lại. Giữ nguyên model, không đụng vào. Khi có câu hỏi đến, tìm kiếm trong document store của bạn các đoạn văn liên quan, dán chúng vào prompt trước câu hỏi, và để model trả lời dựa trên các đoạn văn đó làm context. Document store có thể được cập nhật trong vài phút. Bạn có thể thấy chính xác những tài liệu nào đã được truy xuất. Bản thân model không bao giờ thay đổi. Đây là lý do vì sao RAG là pattern thống trị trong production: nó rẻ hơn, mới hơn, dễ kiểm chứng hơn, và hoạt động được với bất kỳ LLM nào.

## Khái Niệm

### Pattern RAG

Toàn bộ pattern gói gọn trong bốn bước:

```mermaid
graph LR
    Q["User Query"] --> R["Retrieve"]
    R --> A["Augment Prompt"]
    A --> G["Generate"]
    G --> Ans["Answer"]

    subgraph "Retrieve"
        R --> Embed["Embed query"]
        Embed --> Search["Search vector store"]
        Search --> TopK["Return top-k chunks"]
    end

    subgraph "Augment"
        TopK --> Format["Format chunks into prompt"]
        Format --> Combine["Combine with user question"]
    end

    subgraph "Generate"
        Combine --> LLM["LLM generates answer"]
        LLM --> Cite["Answer grounded in retrieved docs"]
    end
```

Query -> Retrieve -> Augment prompt -> Generate. Mọi hệ thống RAG đều tuân theo pattern này. Sự khác biệt giữa các hệ thống RAG trong production nằm ở chi tiết của từng bước: bạn chunk như thế nào, bạn embed như thế nào, bạn search như thế nào, và bạn xây dựng prompt như thế nào.

### Vì Sao RAG Vượt Trội Hơn Fine-Tuning

| Vấn đề | Fine-tuning | RAG |
|---------|------------|-----|
| Chi phí | $1.000-$100.000+ cho mỗi lần training | $0,01-$0,10 mỗi query (embedding + LLM) |
| Độ mới | Lỗi thời cho đến khi được huấn luyện lại | Cập nhật trong vài phút bằng cách re-index tài liệu |
| Khả năng kiểm chứng | Không thể truy vết câu trả lời về nguồn | Có thể hiển thị chính xác các đoạn văn đã truy xuất |
| Hallucination | Vẫn hallucinate tự do | Được bám chặt (grounded) vào các tài liệu đã truy xuất |
| Quyền riêng tư dữ liệu | Dữ liệu huấn luyện bị "nướng" vào trọng số | Tài liệu vẫn nằm trong vector store của bạn |

Fine-tuning thay đổi trọng số của model vĩnh viễn. RAG thay đổi context của model tạm thời. Với hầu hết các ứng dụng, context tạm thời chính là thứ bạn cần.

Trường hợp duy nhất mà fine-tuning thắng thế: khi bạn cần model học theo một phong cách, giọng điệu, hoặc kiểu suy luận cụ thể mà không thể đạt được chỉ bằng prompting. Đối với việc truy xuất kiến thức thực tế, RAG luôn thắng.

### Các Model Embedding

Một embedding model chuyển đổi text thành một vector dày đặc (dense vector). Các đoạn text tương tự nhau sẽ tạo ra các vector nằm gần nhau trong không gian nhiều chiều này. "How do I reset my password?" và "I need to change my password" tạo ra các vector gần như giống hệt nhau dù chia sẻ rất ít từ chung. "The cat sat on the mat" tạo ra một vector rất khác.

Các embedding model phổ biến (danh sách năm 2026, xem Phase 5 · 22 để phân tích đầy đủ):

| Model | Số chiều | Nhà cung cấp | Ghi chú |
|-------|-----------|----------|-------|
| text-embedding-3-small | 1536 (Matryoshka) | OpenAI | Tỷ lệ giá/hiệu năng tốt nhất cho hầu hết trường hợp sử dụng |
| text-embedding-3-large | 3072 (Matryoshka) | OpenAI | Độ chính xác cao hơn, có thể cắt ngắn (truncate) xuống 256/512/1024 |
| Gemini Embedding 2 | 3072 (Matryoshka) | Google | Truy xuất MTEB hàng đầu; context 8K |
| voyage-4 | 1024/2048 (Matryoshka) | Voyage AI | Có các biến thể theo lĩnh vực (code, tài chính, luật) |
| Cohere embed-v4 | 1024 (Matryoshka) | Cohere | Đa ngôn ngữ tốt, context 128K |
| BGE-M3 | 1024 (dense + sparse + ColBERT) | BAAI (open-weight) | Ba góc nhìn từ một model duy nhất |
| Qwen3-Embedding | 4096 (Matryoshka) | Alibaba (open-weight) | Điểm truy xuất open-weight cao nhất |
| all-MiniLM-L6-v2 | 384 | Open-weight (Sentence Transformers) | Baseline để prototype |

Trong bài học này, chúng ta tự xây dựng một embedding đơn giản bằng TF-IDF. Không phải vì TF-IDF là thứ các hệ thống production sử dụng, mà vì nó giúp khái niệm này trở nên cụ thể: text đi vào, một vector đi ra, các text tương tự nhau tạo ra các vector tương tự nhau.

### Độ Tương Đồng Vector

Cho hai vector, làm sao để đo độ tương đồng giữa chúng? Có ba lựa chọn:

**Cosine similarity**: cosine của góc giữa hai vector. Nằm trong khoảng từ -1 (đối lập) đến 1 (giống hệt nhau). Bỏ qua độ lớn (magnitude), chỉ quan tâm đến hướng. Đây là lựa chọn mặc định cho RAG.

```
cosine_sim(a, b) = dot(a, b) / (||a|| * ||b||)
```

**Dot product (tích vô hướng)**: tích trong (inner product) thô. Vector lớn hơn sẽ có điểm cao hơn. Hữu ích khi độ lớn mang thông tin (tài liệu dài hơn có thể liên quan hơn).

```
dot(a, b) = sum(a_i * b_i)
```

**L2 (Euclidean) distance**: khoảng cách theo đường thẳng trong không gian vector. Khoảng cách càng nhỏ = càng tương đồng. Nhạy cảm với sự khác biệt về độ lớn.

```
L2(a, b) = sqrt(sum((a_i - b_i)^2))
```

Cosine similarity là tiêu chuẩn. Nó xử lý tốt các tài liệu có độ dài khác nhau vì nó chuẩn hóa theo độ lớn. Khi ai đó nói "vector search," họ hầu như luôn ngụ ý cosine similarity.

### Các Chiến Lược Chunking

Tài liệu quá dài để embed thành một vector duy nhất. Một file PDF 50 trang có thể tạo ra một embedding rất tệ vì nó chứa hàng chục chủ đề khác nhau. Thay vào đó, bạn chia tài liệu thành các chunk và embed từng chunk riêng biệt.

**Fixed-size chunking**: chia mỗi N token. Đơn giản và dễ dự đoán. Một chunk 512 token với overlap 50 token nghĩa là chunk 1 là token 0-511, chunk 2 là token 462-973, và cứ thế tiếp tục. Overlap đảm bảo bạn không cắt một câu ở một ranh giới không may.

**Semantic chunking**: chia tại các ranh giới tự nhiên. Đoạn văn, section, hoặc markdown header. Mỗi chunk là một đơn vị nghĩa mạch lạc. Phức tạp hơn để triển khai nhưng cho ra kết quả truy xuất tốt hơn.

**Recursive chunking**: thử chia tại ranh giới lớn nhất trước (section header). Nếu một section vẫn còn quá lớn, chia tại ranh giới đoạn văn. Nếu một đoạn văn vẫn còn quá lớn, chia tại ranh giới câu. Đây là cách tiếp cận RecursiveCharacterTextSplitter của LangChain và nó hoạt động tốt trong thực tế.

Kích thước chunk quan trọng hơn người ta nghĩ:

- Quá nhỏ (64-128 token): mỗi chunk thiếu context. "It increased 15% last quarter" không có nghĩa gì nếu không biết "it" ám chỉ điều gì.
- Quá lớn (2048+ token): mỗi chunk bao trùm nhiều chủ đề, làm loãng độ liên quan. Khi bạn tìm dữ liệu doanh thu, bạn nhận về một chunk chỉ 10% nói về doanh thu và 90% nói về nhân sự.
- Điểm vàng (256-512 token): đủ context để tự thân mạch lạc (self-contained), đủ tập trung để liên quan.

Hầu hết các hệ thống RAG trong production dùng chunk 256-512 token với overlap 50 token. Hướng dẫn RAG của Anthropic khuyến nghị khoảng này.

### Vector Database

Sau khi có embedding, bạn cần một nơi để lưu trữ và tìm kiếm chúng. Các lựa chọn:

| Database | Loại | Phù hợp cho |
|----------|------|----------|
| FAISS | Thư viện (in-process) | Prototype, tập dữ liệu nhỏ đến vừa |
| Chroma | DB nhẹ | Phát triển cục bộ, triển khai quy mô nhỏ |
| Pinecone | Dịch vụ được quản lý | Production mà không cần lo vận hành |
| Weaviate | DB mã nguồn mở | Production tự host |
| pgvector | Postgres extension | Đã sẵn dùng Postgres |
| Qdrant | DB mã nguồn mở | Tự host với hiệu năng cao |

Trong bài học này, chúng ta xây dựng một vector store lưu trong bộ nhớ (in-memory) đơn giản. Nó lưu vector trong một list và thực hiện tìm kiếm cosine similarity theo kiểu brute-force. Cách này tương đương với FAISS dùng flat index. Nó scale được đến khoảng 100.000 vector trước khi chậm lại. Các hệ thống production dùng thuật toán approximate nearest neighbor (ANN) như HNSW để tìm kiếm hàng triệu vector trong mili giây.

### Toàn Bộ Pipeline

```mermaid
graph TD
    subgraph "Indexing (offline)"
        D["Documents"] --> C["Chunk"]
        C --> E["Embed each chunk"]
        E --> S["Store vectors + text"]
    end

    subgraph "Querying (online)"
        Q["User query"] --> QE["Embed query"]
        QE --> VS["Vector search (top-k)"]
        VS --> P["Build prompt with chunks"]
        P --> LLM["LLM generates answer"]
    end

    S -.->|"same vector space"| VS
```

Giai đoạn indexing chạy một lần cho mỗi tài liệu (hoặc khi tài liệu được cập nhật). Giai đoạn querying chạy trên mỗi request của người dùng. Trong production, indexing có thể xử lý hàng triệu tài liệu trong nhiều giờ. Querying phải phản hồi trong chưa đầy một giây.

### Các Con Số Thực Tế

Hầu hết các hệ thống RAG trong production dùng các tham số sau:

- **k = 5 đến 10** chunk được truy xuất mỗi query
- **Kích thước chunk = 256 đến 512 token** với overlap 50 token
- **Ngân sách context**: 2.500-5.000 token nội dung truy xuất mỗi query
- **Tổng prompt**: ~8.000-16.000 token (system prompt + chunk truy xuất + lịch sử hội thoại + query người dùng)
- **Số chiều embedding**: 384-3072 tùy model
- **Thông lượng indexing**: 100-1.000 tài liệu mỗi giây với embedding qua API
- **Độ trễ query**: 50-200ms cho truy xuất, 500-3000ms cho generation

```figure
rag-chunking
```

## Thực Hành

### Bước 1: Chunking Tài Liệu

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
```

### Bước 2: Embedding TF-IDF

Chúng ta xây dựng một hàm embedding đơn giản. TF-IDF (Term Frequency-Inverse Document Frequency) không phải là một embedding kiểu neural, nhưng nó chuyển đổi text thành vector theo cách nắm bắt được mức độ quan trọng của từ. Các từ xuất hiện nhiều trong một tài liệu sẽ có TF cao hơn. Các từ hiếm gặp trên toàn bộ corpus sẽ có IDF cao hơn. Tích của hai giá trị này cho ra một vector trong đó các từ quan trọng, đặc trưng có giá trị cao.

```python
import math
from collections import Counter

def build_vocabulary(documents):
    vocab = set()
    for doc in documents:
        vocab.update(doc.lower().split())
    return sorted(vocab)

def compute_tf(text, vocab):
    words = text.lower().split()
    count = Counter(words)
    total = len(words)
    return [count.get(word, 0) / total for word in vocab]

def compute_idf(documents, vocab):
    n = len(documents)
    idf = []
    for word in vocab:
        doc_count = sum(1 for doc in documents if word in doc.lower().split())
        idf.append(math.log((n + 1) / (doc_count + 1)) + 1)
    return idf

def tfidf_embed(text, vocab, idf):
    tf = compute_tf(text, vocab)
    return [t * i for t, i in zip(tf, idf)]
```

### Bước 3: Tìm Kiếm Bằng Cosine Similarity

```python
def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

def search(query_embedding, stored_embeddings, top_k=5):
    scores = []
    for i, emb in enumerate(stored_embeddings):
        sim = cosine_similarity(query_embedding, emb)
        scores.append((i, sim))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]
```

### Bước 4: Xây Dựng Prompt

Đây chính là lúc phần "augmented" trong RAG xảy ra. Lấy các chunk đã truy xuất, định dạng chúng vào một prompt, và yêu cầu LLM trả lời dựa trên context đã cho.

```python
def build_rag_prompt(query, retrieved_chunks):
    context = "\n\n---\n\n".join(
        f"[Source {i+1}]\n{chunk}"
        for i, chunk in enumerate(retrieved_chunks)
    )
    return f"""Answer the question based ONLY on the following context.
If the context doesn't contain enough information, say "I don't have enough information to answer that."

Context:
{context}

Question: {query}

Answer:"""
```

### Bước 5: Pipeline RAG Hoàn Chỉnh

```python
class RAGPipeline:
    def __init__(self):
        self.chunks = []
        self.embeddings = []
        self.vocab = []
        self.idf = []

    def index(self, documents):
        all_chunks = []
        for doc in documents:
            all_chunks.extend(chunk_text(doc))
        self.chunks = all_chunks
        self.vocab = build_vocabulary(all_chunks)
        self.idf = compute_idf(all_chunks, self.vocab)
        self.embeddings = [
            tfidf_embed(chunk, self.vocab, self.idf)
            for chunk in all_chunks
        ]

    def query(self, question, top_k=5):
        query_emb = tfidf_embed(question, self.vocab, self.idf)
        results = search(query_emb, self.embeddings, top_k)
        retrieved = [(self.chunks[i], score) for i, score in results]
        prompt = build_rag_prompt(
            question, [chunk for chunk, _ in retrieved]
        )
        return prompt, retrieved
```

### Bước 6: Generation (mô phỏng)

Trong production, đây là lúc bạn gọi LLM API. Trong bài học này, chúng ta mô phỏng generation bằng cách trích xuất câu liên quan nhất từ context đã truy xuất.

```python
def simple_generate(prompt, retrieved_chunks):
    query_words = set(prompt.lower().split("question:")[-1].split())
    best_sentence = ""
    best_score = 0
    for chunk in retrieved_chunks:
        for sentence in chunk.split("."):
            sentence = sentence.strip()
            if not sentence:
                continue
            words = set(sentence.lower().split())
            overlap = len(query_words & words)
            if overlap > best_score:
                best_score = overlap
                best_sentence = sentence
    return best_sentence if best_sentence else "I don't have enough information."
```

## Ứng Dụng Thực Tế

Với một embedding model và LLM thực sự, code hầu như không thay đổi:

```python
from openai import OpenAI

client = OpenAI()

def embed(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

def generate(prompt):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response.choices[0].message.content
```

Hoặc với Anthropic:

```python
import anthropic

client = anthropic.Anthropic()

def generate(prompt):
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text
```

Pipeline vẫn như cũ. Đổi hàm embedding. Đổi hàm generation. Logic truy xuất, chunking, xây dựng prompt, tất cả đều giống hệt nhau bất kể bạn dùng model nào.

Để lưu trữ vector ở quy mô lớn, hãy thay thế brute-force search bằng một vector database thực thụ:

```python
import chromadb

client = chromadb.Client()
collection = client.create_collection("my_docs")

collection.add(
    documents=chunks,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

results = collection.query(
    query_texts=["What is the refund policy?"],
    n_results=5
)
```

Chroma tự xử lý embedding bên trong (nó dùng all-MiniLM-L6-v2 theo mặc định) và lưu vector trong một database cục bộ. Cùng một pattern, chỉ khác phần hạ tầng bên dưới.

## Triển Khai

Bài học này tạo ra:
- `outputs/prompt-rag-architect.md` -- một prompt để thiết kế hệ thống RAG cho các trường hợp sử dụng cụ thể
- `outputs/skill-rag-pipeline.md` -- một skill dạy agent cách xây dựng và debug RAG pipeline

## Bài Tập

1. Thay thế embedding TF-IDF bằng một cách tiếp cận bag-of-words đơn giản (nhị phân: 1 nếu từ xuất hiện, 0 nếu không). So sánh chất lượng truy xuất trên tập tài liệu mẫu. TF-IDF nên vượt trội hơn vì nó gán trọng số cao hơn cho các từ hiếm.

2. Thử nghiệm với các kích thước chunk khác nhau: thử 50, 100, 200, và 500 từ trên cùng một tập tài liệu. Với mỗi kích thước, chạy cùng 5 query và đếm xem có bao nhiêu query trả về một chunk liên quan trong top-3. Tìm điểm vàng nơi chất lượng truy xuất đạt đỉnh.

3. Thêm metadata vào mỗi chunk (tên tài liệu nguồn, vị trí chunk). Sửa prompt template để bao gồm việc ghi nguồn (source attribution) để LLM trích dẫn nguồn của nó.

4. Triển khai một đánh giá đơn giản: cho 10 cặp câu hỏi-câu trả lời, chạy từng câu hỏi qua RAG pipeline, và đo tỷ lệ phần trăm các chunk đã truy xuất có chứa câu trả lời. Đây chính là retrieval recall tại k.

5. Xây dựng một RAG pipeline nhận biết ngữ cảnh hội thoại (conversation-aware): duy trì lịch sử của 3 lượt trao đổi gần nhất và đưa chúng vào prompt cùng với các chunk đã truy xuất. Kiểm thử với các câu hỏi nối tiếp như "Còn gói doanh nghiệp thì sao?" sau khi hỏi về giá cả.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| RAG | "AI đọc tài liệu của bạn" | Truy xuất các tài liệu liên quan, dán chúng vào prompt, và generate một câu trả lời được bám chặt vào các tài liệu đó |
| Embedding | "Chuyển text thành số" | Một biểu diễn vector dày đặc của text, trong đó các nghĩa tương tự tạo ra các vector tương tự |
| Vector database | "Search engine cho AI" | Một data store được tối ưu để lưu vector và tìm các nearest neighbor theo độ tương đồng |
| Chunking | "Chia tài liệu thành các mảnh" | Chia nhỏ tài liệu thành các đoạn nhỏ hơn (thường 256-512 token) để mỗi đoạn có thể được embed và truy xuất độc lập |
| Cosine similarity | "Hai vector giống nhau đến mức nào" | Cosine của góc giữa hai vector; 1 = cùng hướng hoàn toàn, 0 = vuông góc, -1 = ngược hướng |
| Top-k retrieval | "Lấy k kết quả khớp tốt nhất" | Trả về k chunk tương đồng nhất với query từ vector store |
| Context window | "LLM có thể nhìn thấy bao nhiêu text" | Số token tối đa mà LLM có thể xử lý trong một request duy nhất; các chunk truy xuất phải vừa trong giới hạn này |
| Augmented generation | "Trả lời dựa trên context đã cho" | Tạo ra một phản hồi bằng cách dùng tài liệu đã truy xuất làm context thay vì chỉ dựa vào kiến thức đã huấn luyện |
| TF-IDF | "Chấm điểm mức độ quan trọng của từ" | Term Frequency nhân với Inverse Document Frequency; gán trọng số cho từ theo mức độ đặc trưng của nó trong một corpus |
| Indexing | "Chuẩn bị tài liệu để tìm kiếm" | Quá trình offline gồm chunking, embedding, và lưu trữ tài liệu để chúng có thể được tìm kiếm tại thời điểm query |

## Đọc Thêm

- Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (2020) -- bài báo RAG gốc từ Facebook AI Research, chính thức hóa pattern retrieve-then-generate
- Tài liệu RAG của Anthropic (docs.anthropic.com) -- hướng dẫn thực tiễn về kích thước chunk, xây dựng prompt, và đánh giá
- Pinecone Learning Center, "What is RAG?" -- giải thích trực quan, rõ ràng về RAG pipeline kèm các cân nhắc production
- Sentence-BERT: Reimers & Gurevych (2019) -- bài báo đứng sau các embedding model all-MiniLM, cho thấy cách huấn luyện bi-encoder cho semantic similarity
- [Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering" (EMNLP 2020)](https://arxiv.org/abs/2004.04906) -- bài báo DPR chứng minh dense bi-encoder retrieval vượt trội hơn BM25 trên open-domain QA và đặt nền móng cho các retriever RAG hiện đại.
- [LlamaIndex High-Level Concepts](https://docs.llamaindex.ai/en/stable/getting_started/concepts.html) -- các khái niệm chính cần biết khi xây dựng RAG pipeline: data loader, node parser, index, retriever, response synthesizer.
- [LangChain RAG tutorial](https://python.langchain.com/docs/tutorials/rag/) -- góc nhìn theo hướng ngược lại; cách nhìn "chain-of-runnables" cho cùng một pattern retrieve-then-generate.
