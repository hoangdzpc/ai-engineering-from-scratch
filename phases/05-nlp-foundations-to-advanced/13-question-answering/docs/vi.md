# Hệ thống Question Answering

> Ba hệ thống đã định hình QA hiện đại. Extractive tìm ra các span. Retrieval-augmented gắn chúng vào tài liệu nguồn. Generative tạo ra câu trả lời. Mọi AI assistant hiện đại đều là sự pha trộn của cả ba.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 5 · 11 (Machine Translation), Phase 5 · 10 (Attention Mechanism)
**Thời gian:** ~75 phút

## Vấn đề

Một người dùng gõ "When did the first iPhone launch?" và mong đợi câu trả lời "June 29, 2007." Không phải "Apple's history is long and varied." Cũng không phải "2007" đứng lẻ loi không gắn với câu nào cả. Họ cần một câu trả lời trực tiếp, có căn cứ, và chính xác.

Ba kiến trúc đã thống trị lĩnh vực QA trong thập kỷ qua.

- **Extractive QA.** Cho trước một câu hỏi và một passage được biết là chứa câu trả lời, tìm chỉ số bắt đầu và kết thúc của answer span trong passage đó. SQuAD là benchmark kinh điển.
- **Open-domain QA.** Passage không được cho trước. Phải retrieve passage liên quan trước, rồi mới extract hoặc generate câu trả lời. Đây là nền tảng của mọi pipeline RAG hiện nay.
- **Generative / Closed-book QA.** Một large language model trả lời dựa trên bộ nhớ tham số (parametric memory) của nó. Không có retrieval. Nhanh nhất khi inference, nhưng kém tin cậy nhất về mặt sự kiện.

Xu hướng năm 2026 là hybrid: retrieve một vài passage tốt nhất, rồi prompt một generative model để trả lời dựa trên các passage đó. Đó chính là RAG, và bài 14 sẽ đi sâu vào phần retrieval. Bài này xây dựng phần QA.

## Khái niệm

![QA architectures: extractive, retrieval-augmented, generative](../assets/qa.svg)

**Extractive.** Encode câu hỏi và passage cùng nhau bằng một transformer (họ BERT). Huấn luyện hai head để dự đoán chỉ số token bắt đầu và kết thúc của câu trả lời. Loss là cross-entropy trên các vị trí hợp lệ. Output là một span trích từ passage. Không bao giờ hallucinate (do cách xây dựng), nhưng cũng không bao giờ xử lý được các câu hỏi mà passage không thể trả lời (cũng do cách xây dựng).

**Retrieval-augmented (RAG).** Gồm hai giai đoạn. Đầu tiên, một retriever tìm ra top-`k` passage từ một corpus. Thứ hai, một reader (extractive hoặc generative) tạo ra câu trả lời dựa trên các passage đó. Việc tách retriever và reader cho phép huấn luyện và đánh giá độc lập từng phần. RAG hiện đại thường thêm một reranker ở giữa hai giai đoạn này.

**Generative.** Một decoder-only LLM (GPT, Claude, Llama) trả lời dựa trên trọng số đã học. Không có bước retrieval. Rất tốt với kiến thức phổ thông, nhưng thảm họa với các sự kiện hiếm hoặc gần đây. Tỷ lệ hallucination tỷ lệ nghịch với tần suất xuất hiện của sự kiện trong dữ liệu pretraining.

## Xây dựng

### Bước 1: extractive QA với model đã pretrain

```python
from transformers import pipeline

qa = pipeline("question-answering", model="deepset/roberta-base-squad2")

passage = (
    "Apple Inc. released the first iPhone on June 29, 2007. "
    "The device was announced by Steve Jobs at Macworld in January 2007."
)
question = "When was the first iPhone released?"

answer = qa(question=question, context=passage)
print(answer)
```

```python
{'score': 0.98, 'start': 57, 'end': 70, 'answer': 'June 29, 2007'}
```

`deepset/roberta-base-squad2` được huấn luyện trên SQuAD 2.0, bộ dữ liệu bao gồm cả các câu hỏi không có câu trả lời (unanswerable). Mặc định, pipeline `question-answering` trả về span có điểm cao nhất kể cả khi null score của model thắng, nó *không* tự động trả về câu trả lời rỗng. Để có hành vi "no answer" tường minh, truyền `handle_impossible_answer=True` vào lời gọi pipeline: khi đó pipeline chỉ trả về câu trả lời rỗng khi null score vượt qua mọi span score. Dù thế nào cũng luôn kiểm tra trường `score`.

### Bước 2: pipeline retrieval-augmented (bản phác thảo)

```python
from sentence_transformers import SentenceTransformer
import numpy as np

encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

corpus = [
    "Apple Inc. released the first iPhone on June 29, 2007.",
    "Macworld 2007 featured the iPhone announcement by Steve Jobs.",
    "Android launched in 2008 as Google's mobile operating system.",
    "The first iPod was released in 2001.",
]
corpus_embeddings = encoder.encode(corpus, normalize_embeddings=True)


def retrieve(question, top_k=2):
    q_emb = encoder.encode([question], normalize_embeddings=True)
    sims = (corpus_embeddings @ q_emb.T).squeeze()
    order = np.argsort(-sims)[:top_k]
    return [corpus[i] for i in order]


def answer(question):
    passages = retrieve(question, top_k=2)
    combined = " ".join(passages)
    return qa(question=question, context=combined)


print(answer("When was the first iPhone released?"))
```

Pipeline hai giai đoạn. Dense retriever (Sentence-BERT) tìm các passage liên quan dựa trên độ tương đồng ngữ nghĩa (semantic similarity). Extractive reader (RoBERTa-SQuAD) trích answer span từ các top passage đã gộp lại. Cách này hoạt động tốt trên corpus nhỏ. Với corpus hàng triệu tài liệu, hãy dùng FAISS hoặc một vector database.

### Bước 3: generative với RAG

```python
def rag_generate(question, llm):
    passages = retrieve(question, top_k=3)
    prompt = f"""Context:
{chr(10).join('- ' + p for p in passages)}

Question: {question}

Answer using only the context above. If the context does not contain the answer, say "I don't know."
"""
    return llm(prompt)
```

Mẫu prompt (prompt pattern) rất quan trọng. Việc yêu cầu tường minh model bám vào context và trả lời "I don't know" khi context không đủ giúp giảm tỷ lệ hallucination từ 40-60% so với prompting đơn giản (naive). Các mẫu phức tạp hơn còn thêm citation, confidence score, và structured extraction.

### Bước 4: đánh giá phản ánh thực tế

SQuAD dùng **Exact Match (EM)** và **token-level F1**. EM là khớp chặt sau khi chuẩn hóa (viết thường, bỏ dấu câu, loại mạo từ), dự đoán hoặc khớp chính xác hoặc bị tính 0 điểm. F1 được tính trên độ chồng lấp token giữa dự đoán và tham chiếu, cho điểm một phần. Cả hai đều đánh giá thấp các câu diễn đạt lại (paraphrase): "June 29, 2007" so với "June 29th, 2007" thường được 0 EM (số thứ tự phá vỡ quá trình chuẩn hóa) nhưng vẫn đạt F1 đáng kể nhờ các token chồng lấp.

Đối với QA production:

- **Độ chính xác câu trả lời** (do LLM hoặc con người đánh giá, vì các metric không nắm bắt được sự tương đương ngữ nghĩa).
- **Độ chính xác citation.** Passage được trích dẫn có thực sự hỗ trợ cho câu trả lời không? Việc này dễ kiểm tra tự động bằng cách so khớp chuỗi giữa citation được sinh ra và passage đã retrieve.
- **Refusal calibration.** Khi câu trả lời không nằm trong các passage đã retrieve, hệ thống có trả lời đúng "I don't know" không? Đo tỷ lệ tự tin sai (false confidence rate).
- **Retrieval recall.** Trước khi đánh giá reader, hãy đo xem retriever có đưa được passage đúng vào top-`k` hay không. Reader không thể khắc phục việc thiếu passage.

### RAGAS: framework đánh giá production năm 2026

`RAGAS` được thiết kế riêng cho hệ thống RAG và là mặc định được triển khai rộng rãi năm 2026. Nó chấm điểm bốn khía cạnh mà không cần gold reference:

- **Faithfulness (độ trung thực).** Mỗi claim trong câu trả lời có xuất phát từ context đã retrieve không? Được đo bằng entailment dựa trên NLI. Đây là metric hallucination chính của bạn.
- **Answer relevance (độ liên quan của câu trả lời).** Câu trả lời có giải quyết đúng câu hỏi không? Được đo bằng cách sinh các câu hỏi giả định từ câu trả lời rồi so sánh với câu hỏi thật.
- **Context precision.** Trong số các chunk đã retrieve, tỷ lệ nào thực sự liên quan? Precision thấp nghĩa là prompt bị nhiễu.
- **Context recall.** Tập retrieve có chứa đủ mọi thông tin cần thiết không? Recall thấp nghĩa là reader không thể thành công.

Việc chấm điểm không cần reference (reference-free) cho phép bạn đánh giá trên traffic production thực tế mà không cần gold answer đã được tuyển chọn. Thêm LLM-as-judge lên trên cho các câu hỏi mở, nơi các metric exact-match trở nên vô dụng.

`pip install ragas`. Cắm retriever + reader của bạn vào. Nhận về bốn giá trị số cho mỗi query. Cảnh báo khi có regression.

## Ứng dụng

Stack năm 2026.

| Use case | Khuyến nghị |
|---------|-------------|
| Cho trước passage, tìm answer span | `deepset/roberta-base-squad2` |
| Trên một corpus cố định, closed-book không chấp nhận được | RAG: dense retriever + LLM reader |
| Real-time trên một document store | RAG với retriever hybrid (BM25 + dense) + reranker (bài 14) |
| Conversational QA (câu hỏi tiếp nối) | LLM với lịch sử hội thoại + RAG ở mỗi lượt |
| Miền có tính pháp lý cao, yêu cầu độ chính xác tuyệt đối | Extractive trên corpus có thẩm quyền; không bao giờ chỉ dùng generative đơn thuần |

Extractive QA không còn thời thượng vào năm 2026 vì RAG với LLM xử lý được nhiều trường hợp hơn. Nó vẫn được dùng trong các bối cảnh yêu cầu trích dẫn nguyên văn: nghiên cứu pháp lý, tuân thủ quy định (regulatory compliance), công cụ audit.

## Triển khai

Lưu thành `outputs/skill-qa-architect.md`:

```markdown
---
name: qa-architect
description: Choose QA architecture, retrieval strategy, and evaluation plan.
version: 1.0.0
phase: 5
lesson: 13
tags: [nlp, qa, rag]
---

Given requirements (corpus size, question type, factuality constraint, latency budget), output:

1. Architecture. Extractive, RAG with extractive reader, RAG with generative reader, or closed-book LLM. One-sentence reason.
2. Retriever. None, BM25, dense (name the encoder), or hybrid.
3. Reader. SQuAD-tuned model, LLM by name, or "domain-fine-tuned DistilBERT."
4. Evaluation. EM + F1 for extractive benchmarks; answer accuracy + citation accuracy + refusal calibration for production. Name what you are measuring and how you are measuring it.

Refuse closed-book LLM answers for regulatory or compliance-sensitive questions. Refuse any QA system without a retrieval-recall baseline (you cannot evaluate the reader without knowing the retriever surfaced the right passage). Flag questions that require multi-hop reasoning as needing specialized multi-hop retrievers like HotpotQA-trained systems.
```

## Bài tập

1. **Dễ.** Thiết lập pipeline extractive SQuAD ở trên với 10 passage Wikipedia. Tự tạo 10 câu hỏi. Đo xem câu trả lời đúng bao nhiêu lần. Bạn nên thấy 7-9 câu đúng nếu passage và câu hỏi đều sạch sẽ.
2. **Trung bình.** Thêm một refusal classifier. Khi điểm retrieval cao nhất dưới một ngưỡng (chẳng hạn 0.3 cosine), trả về "I don't know" thay vì gọi reader. Tinh chỉnh ngưỡng trên một tập held-out.
3. **Khó.** Xây dựng một pipeline RAG trên một corpus 10.000 tài liệu tùy chọn. Triển khai hybrid retrieval (BM25 + dense) với RRF fusion (xem bài 14). Đo độ chính xác câu trả lời có và không có bước hybrid. Ghi lại loại câu hỏi nào hưởng lợi nhiều nhất.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Extractive QA | Tìm answer span | Dự đoán chỉ số bắt đầu và kết thúc của câu trả lời trong một passage cho trước. |
| Open-domain QA | QA trên một corpus | Không có passage cho trước; phải retrieve rồi mới trả lời. |
| RAG | Retrieve rồi generate | Retrieval-augmented generation. Pipeline retriever + reader. |
| SQuAD | Benchmark kinh điển | Stanford Question Answering Dataset. Các metric EM + F1. |
| Hallucination | Câu trả lời bịa đặt | Output của reader không được context đã retrieve hỗ trợ. |
| Refusal calibration | Biết khi nào nên im lặng | Hệ thống trả lời đúng "I don't know" khi không thể trả lời. |

## Đọc thêm

- [Rajpurkar et al. (2016). SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250), bài báo benchmark.
- [Karpukhin et al. (2020). Dense Passage Retrieval for Open-Domain QA](https://arxiv.org/abs/2004.04906), DPR, dense retriever kinh điển cho QA.
- [Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), bài báo đã đặt tên cho RAG.
- [Gao et al. (2023). Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997), khảo sát toàn diện về RAG.
