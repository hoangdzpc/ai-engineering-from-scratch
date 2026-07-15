# Embedding Models, Deep Dive Năm 2026

> Word2Vec cho bạn một vector cho mỗi từ. Các embedding model hiện đại cho bạn một vector cho mỗi đoạn văn (passage), đa ngôn ngữ (cross-lingual), với các dạng biểu diễn sparse, dense, và multi-vector, có kích thước phù hợp với index của bạn. Chọn sai và hệ thống RAG của bạn sẽ truy xuất nhầm thứ.

**Loại:** Learn
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 5 · 03 (Word2Vec), Phase 5 · 14 (Information Retrieval)
**Thời gian:** ~60 phút

## Vấn đề

Hệ thống RAG của bạn truy xuất nhầm đoạn văn 40% số lần. Thủ phạm hiếm khi là vector database hay prompt. Đó chính là embedding model.

Chọn một embedding vào năm 2026 nghĩa là phải cân nhắc trên năm trục:

1. **Dense vs sparse vs multi-vector.** Một vector cho mỗi đoạn văn, hoặc một vector cho mỗi token, hoặc một bag of words có trọng số thưa (sparse).
2. **Độ phủ ngôn ngữ (language coverage).** Các model đơn ngữ tiếng Anh (monolingual) vẫn thắng thế trên các tác vụ chỉ dùng tiếng Anh. Các model đa ngôn ngữ (multilingual) thắng thế khi corpus bị trộn lẫn nhiều ngôn ngữ.
3. **Độ dài context.** 512 token so với 8,192 so với 32,768, và dung lượng hiệu dụng thực tế thường chỉ bằng 60-70% con số tối đa được quảng cáo.
4. **Ngân sách số chiều (dimension budget).** 3,072 số float ở độ chính xác đầy đủ = 12 KB cho mỗi vector. Với 100 triệu vector, chi phí lưu trữ là $1,300/tháng. Cắt bớt theo Matryoshka giảm con số này đi 4×.
5. **Open vs hosted.** Open-weight (trọng số mở) nghĩa là bạn kiểm soát toàn bộ stack và dữ liệu. Hosted (được lưu trữ bởi bên thứ ba) nghĩa là bạn đánh đổi quyền kiểm soát để luôn có phiên bản mới nhất.

Bài học này chỉ rõ các đánh đổi để bạn có thể chọn dựa trên bằng chứng, chứ không phải dựa theo thứ gì đang thịnh hành ở quý trước.

## Khái niệm

![Dense, sparse, and multi-vector embeddings](../assets/embedding-modes.svg)

**Dense embeddings.** Một vector cho mỗi đoạn văn (thường 384-3,072 chiều). Cosine similarity xếp hạng các đoạn văn theo độ gần về ngữ nghĩa. OpenAI `text-embedding-3-large`, BGE-M3 ở chế độ dense, Voyage-3. Lựa chọn mặc định.

**Sparse embeddings.** Theo kiểu SPLADE. Một transformer dự đoán một trọng số cho mọi token trong vocab, sau đó đưa phần lớn về 0. Kết quả là một vector thưa (sparse) có kích thước |vocab|. Nắm bắt việc khớp từ vựng (lexical matching, giống BM25) nhưng với trọng số từ được học. Mạnh với các truy vấn nặng về từ khóa.

**Multi-vector (late interaction).** ColBERTv2, Jina-ColBERT. Một vector cho mỗi token. Chấm điểm bằng MaxSim: với mỗi token trong query, tìm token gần nhất trong document, rồi cộng dồn điểm số. Tốn kém hơn để lưu trữ và chấm điểm, nhưng thắng thế với các query dài và corpus đặc thù theo domain.

**BGE-M3: cả ba cùng lúc.** Một model duy nhất xuất ra đồng thời cả ba dạng biểu diễn dense, sparse, và multi-vector. Mỗi dạng có thể được truy vấn độc lập; các điểm số được hợp nhất qua tổng có trọng số. Lựa chọn mặc định của năm 2026 khi bạn muốn sự linh hoạt từ một checkpoint duy nhất.

**Matryoshka Representation Learning.** Được huấn luyện sao cho N chiều đầu tiên của vector tạo thành một embedding độc lập vẫn hữu ích. Cắt một vector 1,536 chiều xuống còn 256 chiều và chỉ đánh đổi ~1% độ chính xác để tiết kiệm 6× dung lượng lưu trữ. Được hỗ trợ bởi OpenAI text-3, Cohere v4, Voyage-4, Jina v5, Gemini Embedding 2, Nomic v1.5+.

### Bảng xếp hạng MTEB chỉ kể một phần câu chuyện

Massive Text Embedding Benchmark, 56 tác vụ trải trên 8 loại tác vụ khi ra mắt (2022), mở rộng lên hơn 100 tác vụ trong MTEB v2. Đầu năm 2026, Gemini Embedding 2 đứng đầu về retrieval (67.71 MTEB-R). Cohere embed-v4 dẫn đầu bảng chung (65.2 MTEB). BGE-M3 dẫn đầu nhóm open-weight đa ngôn ngữ (63.0). Bảng xếp hạng là cần thiết nhưng chưa đủ, luôn phải benchmark trên domain của riêng bạn.

### Mẫu hình ba tầng

| Trường hợp sử dụng | Pattern |
|----------|---------|
| Lượt lọc nhanh đầu tiên | Dense bi-encoder (BGE-M3, text-3-small) |
| Tăng cường recall | Sparse (SPLADE, BGE-M3 sparse) + hợp nhất RRF |
| Tăng precision trên top-50 | Multi-vector (ColBERTv2) hoặc cross-encoder reranker |

Hầu hết các stack production đều dùng cả ba.

## Xây dựng

### Bước 1: baseline, dense embeddings với Sentence-BERT

```python
from sentence_transformers import SentenceTransformer
import numpy as np

encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")
corpus = [
    "The first iPhone launched in 2007.",
    "Apple released the iPod in 2001.",
    "Android is an operating system from Google.",
]
emb = encoder.encode(corpus, normalize_embeddings=True)

query = "When was the iPhone released?"
q_emb = encoder.encode([query], normalize_embeddings=True)[0]
scores = emb @ q_emb
print(sorted(enumerate(scores), key=lambda x: -x[1]))
```

`normalize_embeddings=True` khiến dot product bằng với cosine similarity. Luôn luôn bật tùy chọn này.

### Bước 2: cắt Matryoshka (Matryoshka truncation)

```python
def truncate(vectors, dim):
    out = vectors[:, :dim]
    return out / np.linalg.norm(out, axis=1, keepdims=True)

emb_256 = truncate(emb, 256)
emb_128 = truncate(emb, 128)
```

Chuẩn hóa lại sau khi cắt. Nomic v1.5, OpenAI text-3, và Voyage-4 được huấn luyện sao cho việc này không mất mát thông tin (lossless) ở vài mức đầu tiên. Các model không phải Matryoshka (Sentence-BERT gốc) suy giảm mạnh khi bị cắt bớt.

### Bước 3: đa chức năng (multi-functionality) của BGE-M3

```python
from FlagEmbedding import BGEM3FlagModel

model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

output = model.encode(
    corpus,
    return_dense=True,
    return_sparse=True,
    return_colbert_vecs=True,
)
# output["dense_vecs"]:    (n_docs, 1024)
# output["lexical_weights"]: list of dict {token_id: weight}
# output["colbert_vecs"]:  list of (n_tokens, 1024) arrays
```

Ba index, một lần gọi inference. Hợp nhất điểm số:

```python
dense_score = ... # cosine over dense_vecs
sparse_score = model.compute_lexical_matching_score(q_lex, d_lex)
colbert_score = model.colbert_score(q_col, d_col)
final = 0.4 * dense_score + 0.2 * sparse_score + 0.4 * colbert_score
```

Tinh chỉnh các trọng số này theo domain của bạn.

### Bước 4: đánh giá MTEB trên một tác vụ tùy chỉnh

```python
from mteb import MTEB

tasks = ["ArguAna", "SciFact", "NFCorpus"]
evaluation = MTEB(tasks=tasks)
results = evaluation.run(encoder, output_folder="./mteb-results")
```

Chạy các model ứng viên của bạn trên một tập con *mang tính đại diện*. Đừng chỉ tin vào thứ hạng trên bảng xếp hạng, domain của bạn mới là điều quan trọng.

### Bước 5: tự viết cosine từ đầu

Xem `code/main.py`. Embeddings dùng Hashing Trick lấy trung bình (Averaged Hashing Trick, chỉ dùng stdlib). Không thể cạnh tranh với transformer embeddings, nhưng cho thấy hình dạng chung của bài toán: tokenize → vector → chuẩn hóa → dot product.

## Cạm bẫy

- **Dùng cùng một model cho query và doc.** Một số model (Voyage, Jina-ColBERT) dùng asymmetric encoding (mã hóa bất đối xứng), query và document đi qua các đường xử lý khác nhau. Luôn kiểm tra model card.
- **Thiếu prefix.** Các model `bge-*` cần thêm `"Represent this sentence for searching relevant passages: "` vào trước query. Bạn sẽ mất 3-5 điểm recall nếu quên việc này.
- **Cắt Matryoshka quá tay.** 1,536 → 256 thường an toàn. 1,536 → 64 thì không. Hãy validate trên tập eval của bạn.
- **Cắt bớt context.** Hầu hết các model âm thầm cắt bớt input vượt quá độ dài tối đa. Tài liệu dài cần được chunking (xem bài học 23).
- **Bỏ qua đuôi latency (latency tail).** Điểm MTEB không thể hiện p99 latency. Một model 600M có thể hơn một model 335M 2 điểm nhưng tốn chi phí gấp 3× cho mỗi truy vấn.

## Ứng dụng

Bộ công cụ (stack) năm 2026:

| Tình huống | Lựa chọn |
|-----------|------|
| Chỉ tiếng Anh, nhanh, dùng API | `text-embedding-3-large` hoặc `voyage-3-large` |
| Open-weight, tiếng Anh | `BAAI/bge-large-en-v1.5` |
| Open-weight, đa ngôn ngữ | `BAAI/bge-m3` hoặc `Qwen3-Embedding-8B` |
| Context dài (32k+) | Voyage-3-large, Cohere embed-v4, Qwen3-Embedding-8B |
| Triển khai chỉ dùng CPU | Nomic Embed v2 (137M tham số, MoE) |
| Hạn chế về lưu trữ | Cắt theo Matryoshka + lượng tử hóa int8 |
| Truy vấn nặng về từ khóa | Thêm SPLADE sparse, hợp nhất RRF với dense |

Mẫu hình năm 2026: bắt đầu với BGE-M3 hoặc text-3-large, đánh giá trên domain của bạn bằng MTEB, đổi model nếu có một model chuyên biệt theo domain thắng hơn 3 điểm.

## Triển khai

Lưu thành `outputs/skill-embedding-picker.md`:

```markdown
---
name: embedding-picker
description: Pick embedding model, dimension, and retrieval mode for a given corpus and deployment.
version: 1.0.0
phase: 5
lesson: 22
tags: [nlp, embeddings, retrieval]
---

Given a corpus (size, languages, domain, avg length), deployment target (cloud / edge / on-prem), latency budget, and storage budget, output:

1. Model. Named checkpoint or API. One-sentence reason.
2. Dimension. Full / Matryoshka-truncated / int8-quantized. Reason tied to storage budget.
3. Mode. Dense / sparse / multi-vector / hybrid. Reason.
4. Query prefix / template if required by the model card.
5. Evaluation plan. MTEB tasks relevant to domain + held-out domain eval with nDCG@10.

Refuse recommendations that truncate Matryoshka to <64 dims without domain validation. Refuse ColBERTv2 for corpora under 10k passages (overhead not justified). Flag long-document corpora (>8k tokens) routed to models with 512-token windows.
```

## Bài tập

1. **Dễ.** Encode 100 câu bằng `bge-small-en-v1.5` ở số chiều đầy đủ (384), sau đó ở Matryoshka 128. Đo mức giảm MRR trên 10 query.
2. **Trung bình.** So sánh BGE-M3 ở chế độ dense, sparse, và colbert trên 500 đoạn văn từ domain của bạn. Chế độ nào thắng về recall@10? Việc hợp nhất RRF có vượt qua chế độ đơn lẻ tốt nhất không?
3. **Khó.** Chạy MTEB trên ba model ứng viên với 2 tác vụ hàng đầu trong domain của bạn. Báo cáo điểm MTEB, p99 latency trên một batch 100 query, và $/1M query. Chọn ra model tối ưu Pareto.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Dense embedding | Vector | Một vector kích thước cố định cho mỗi văn bản. Dùng cosine similarity để xếp hạng. |
| Sparse embedding | BM25 được học | Một trọng số cho mỗi token trong vocab; đa phần là 0; được huấn luyện end-to-end. |
| Multi-vector | Kiểu ColBERT | Một vector cho mỗi token; chấm điểm bằng MaxSim; index lớn hơn, recall tốt hơn. |
| Matryoshka | Chiêu "búp bê Nga" | N chiều đầu tiên tự nó đã là một embedding nhỏ hơn nhưng vẫn hợp lệ. |
| MTEB | Bộ benchmark | Massive Text Embedding Benchmark, 56 tác vụ khi ra mắt, hơn 100 trong v2. |
| BEIR | Bộ benchmark cho retrieval | 18 tác vụ retrieval zero-shot; thường được trích dẫn về độ bền vững liên domain. |
| Asymmetric encoding | Đường xử lý query khác doc | Model dùng các phép chiếu khác nhau cho query và document. |

## Đọc thêm

- [Reimers, Gurevych (2019). Sentence-BERT](https://arxiv.org/abs/1908.10084), bài báo về bi-encoder.
- [Muennighoff et al. (2022). MTEB: Massive Text Embedding Benchmark](https://arxiv.org/abs/2210.07316), bài báo về bảng xếp hạng.
- [Chen et al. (2024). BGE-M3: Multi-lingual, Multi-functionality, Multi-granularity](https://arxiv.org/abs/2402.03216), model hợp nhất ba chế độ.
- [Kusupati et al. (2022). Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147), mục tiêu huấn luyện theo bậc thang số chiều.
- [Santhanam et al. (2022). ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction](https://arxiv.org/abs/2112.01488), late interaction trong production.
- [MTEB leaderboard on Hugging Face](https://huggingface.co/spaces/mteb/leaderboard), bảng xếp hạng trực tiếp.
