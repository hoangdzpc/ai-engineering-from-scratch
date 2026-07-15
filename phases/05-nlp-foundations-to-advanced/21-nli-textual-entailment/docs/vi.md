# Natural Language Inference - Textual Entailment

> "t entails h" nghĩa là một con người khi đọc t sẽ kết luận rằng h là đúng. NLI là bài toán dự đoán entailment / contradiction / neutral. Nhìn bề ngoài thì nhàm chán, nhưng lại là thành phần cốt lõi trong production.

**Loại:** Học
**Ngôn ngữ:** Python
**Kiến thức cần có:** Phase 5 · 05 (Sentiment Analysis), Phase 5 · 13 (Question Answering)
**Thời gian:** ~60 phút

## Vấn đề

Bạn đã xây một summarizer. Nó tạo ra một bản tóm tắt. Làm sao bạn biết bản tóm tắt đó không chứa hallucination?

Bạn đã xây một chatbot. Nó trả lời "có." Làm sao bạn biết câu trả lời đó được hỗ trợ bởi đoạn văn bản được truy xuất (retrieved passage)?

Bạn cần phân loại 10.000 bài báo theo chủ đề. Bạn không có nhãn huấn luyện. Bạn có thể tái sử dụng một model có sẵn không?

Cả ba vấn đề trên đều quy về Natural Language Inference (NLI). NLI đặt câu hỏi: cho một premise `t` và một hypothesis `h`, thì `h` có được entailed (suy ra) từ `t`, bị contradicted (mâu thuẫn), hay neutral (không liên quan)?

- **Kiểm tra hallucination:** `t` = tài liệu nguồn, `h` = một claim trong bản tóm tắt. Không entailment nghĩa là hallucination.
- **Grounded QA:** `t` = đoạn văn bản được truy xuất, `h` = câu trả lời được sinh ra. Không entailment nghĩa là bịa đặt (fabrication).
- **Zero-shot classification:** `t` = tài liệu, `h` = nhãn được diễn đạt thành câu ("Đây là về thể thao"). Entailment = nhãn được dự đoán.

Một bài toán, ba ứng dụng thực tế. Đây là lý do vì sao mọi framework đánh giá RAG đều có một model NLI chạy ngầm bên dưới.

## Khái niệm

![NLI: three-way classification, premise vs hypothesis](../assets/nli.svg)

**Ba nhãn.**

- **Entailment.** `t` → `h`. "Con mèo đang nằm trên thảm" entail "Có một con mèo."
- **Contradiction.** `t` → ¬`h`. "Con mèo đang nằm trên thảm" contradict "Không có con mèo nào cả."
- **Neutral.** Không suy ra được gì theo chiều nào cả. "Con mèo đang nằm trên thảm" là neutral so với "Con mèo đang đói."

**Không phải logical entailment.** NLI là *natural* language inference, tức là suy luận theo cách một người đọc bình thường sẽ suy ra, chứ không phải logic chặt chẽ. "John đã dắt chó của anh ấy đi dạo" entail "John có một con chó" trong NLI, nhưng logic vị từ bậc nhất (first-order logic) chặt chẽ chỉ chấp nhận điều đó nếu bạn tiên đề hóa (axiomatize) khái niệm sở hữu.

**Các bộ dữ liệu (Datasets).**

- **SNLI** (2015). 570k cặp được con người gán nhãn, premise là các caption ảnh. Domain hẹp.
- **MultiNLI** (2017). 433k cặp trải trên 10 thể loại (genres). Là bộ dữ liệu huấn luyện chuẩn tính đến năm 2026.
- **ANLI** (2019). Adversarial NLI. Con người viết các ví dụ được thiết kế đặc biệt để đánh bại các model hiện có. Khó hơn.
- **DocNLI, ConTRoL** (2020-21). Premise dài cỡ tài liệu (document-length). Kiểm tra khả năng suy luận multi-hop và tầm xa (long-range).

**Kiến trúc.** Một transformer encoder (BERT, RoBERTa, DeBERTa) đọc `[CLS] premise [SEP] hypothesis [SEP]`. Biểu diễn `[CLS]` được đưa vào một softmax 3 lớp. Huấn luyện trên MNLI, đánh giá trên các benchmark held-out, đạt độ chính xác trên 90% với các cặp in-distribution.

**Zero-shot qua NLI.** Cho một tài liệu và các nhãn ứng viên, biến mỗi nhãn thành một hypothesis ("Văn bản này nói về thể thao"). Tính xác suất entailment cho từng nhãn. Chọn nhãn có xác suất cao nhất. Đây chính là cơ chế đứng sau pipeline `zero-shot-classification` của Hugging Face.

## Thực hành

### Bước 1: chạy một model NLI đã được huấn luyện sẵn (pretrained)

```python
from transformers import pipeline

nli = pipeline("text-classification",
               model="facebook/bart-large-mnli",
               top_k=None)  # return all labels; replaces deprecated return_all_scores=True

premise = "The cat is sleeping on the couch."
hypothesis = "There is a cat in the room."

result = nli({"text": premise, "text_pair": hypothesis})[0]
print(result)
# [{'label': 'entailment', 'score': 0.97},
#  {'label': 'neutral', 'score': 0.02},
#  {'label': 'contradiction', 'score': 0.01}]
```

Đối với NLI trong production, `facebook/bart-large-mnli` và `microsoft/deberta-v3-large-mnli` là các lựa chọn mặc định mã nguồn mở. DeBERTa-v3 dẫn đầu các bảng xếp hạng (leaderboards).

### Bước 2: zero-shot classification

```python
zs = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

text = "The stock market rallied after the central bank cut interest rates."
labels = ["finance", "sports", "politics", "technology"]

result = zs(text, candidate_labels=labels)
print(result)
# {'labels': ['finance', 'politics', 'technology', 'sports'],
#  'scores': [0.92, 0.05, 0.02, 0.01]}
```

Template mặc định là "This example is about {label}." Bạn có thể tùy chỉnh bằng `hypothesis_template`. Không cần dữ liệu huấn luyện. Không cần fine-tuning. Hoạt động ngay ra khỏi hộp (out of the box).

### Bước 3: kiểm tra faithfulness cho RAG

```python
def is_faithful(answer, context, threshold=0.5):
    result = nli({"text": context, "text_pair": answer})[0]
    entail = next(s for s in result if s["label"] == "entailment")
    return entail["score"] > threshold
```

Đây là phần lõi của RAGAS faithfulness. Tách câu trả lời được sinh ra thành các claim nguyên tử (atomic claims). Kiểm tra từng claim với context đã được truy xuất. Báo cáo tỷ lệ claim entail được.

### Bước 4: tự viết một NLI classifier (mang tính khái niệm)

Xem `code/main.py` cho một phiên bản đồ chơi (toy) chỉ dùng thư viện chuẩn: premise và hypothesis được so sánh qua độ chồng lấp từ vựng (lexical overlap) cộng với phát hiện phủ định (negation detection). Không thể cạnh tranh với các model transformer, nhưng nó cho thấy hình dạng của bài toán: hai văn bản đầu vào, một nhãn 3 lớp đầu ra, loss = cross-entropy trên `{entail, contradict, neutral}`.

## Cạm bẫy

- **Hypothesis-only shortcuts.** Các model có thể dự đoán nhãn chỉ dựa vào hypothesis, đạt khoảng 60% trên SNLI, vì các từ "not", "nobody", "never" tương quan với contradiction. Đây là một baseline mạnh để phát hiện label leakage.
- **Lexical overlap heuristic.** Heuristic subsequence ("mọi subsequence đều được entail") vượt qua được SNLI nhưng thất bại trên HANS/ANLI. Hãy dùng các benchmark adversarial.
- **Suy giảm ở văn bản dài (document-length).** Các model NLI cho câu đơn giảm hơn 20 điểm F1 khi gặp premise dài cỡ tài liệu. Hãy dùng các model được huấn luyện trên DocNLI cho ngữ cảnh dài.
- **Độ nhạy với template trong zero-shot.** "This example is about {label}" so với "{label}" so với "The topic is {label}" có thể làm độ chính xác dao động hơn 10 điểm. Hãy tinh chỉnh (tune) template.
- **Lệch domain.** MNLI được huấn luyện trên tiếng Anh tổng quát. Văn bản pháp lý, y tế, khoa học cần các model NLI chuyên biệt cho domain (ví dụ: SciNLI, MedNLI).

## Ứng dụng

Bộ công cụ (stack) năm 2026:

| Trường hợp sử dụng | Model |
|---------|-------|
| NLI tổng quát | `microsoft/deberta-v3-large-mnli` |
| Nhanh / edge | `cross-encoder/nli-deberta-v3-base` |
| Zero-shot classification (nhẹ) | `facebook/bart-large-mnli` |
| NLI cấp tài liệu (document-level) | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` |
| Đa ngôn ngữ | `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli` |
| Phát hiện hallucination trong RAG | Tầng NLI bên trong RAGAS / DeepEval |

Mẫu hình meta năm 2026: NLI là "băng dính" (duct tape) của bài toán hiểu văn bản. Bất cứ khi nào bạn cần trả lời "liệu A có support B không?" hay "liệu A có contradict B không?", hãy dùng NLI trước khi gọi thêm một lần LLM khác.

## Đóng gói (Ship It)

Lưu thành `outputs/skill-nli-picker.md`:

```markdown
---
name: nli-picker
description: Pick an NLI model, label template, and evaluation setup for a classification / faithfulness / zero-shot task.
version: 1.0.0
phase: 5
lesson: 21
tags: [nlp, nli, zero-shot]
---

Given a use case (faithfulness check, zero-shot classification, document-level inference), output:

1. Model. Named NLI checkpoint. Reason tied to domain, length, language.
2. Template (if zero-shot). Verbalization pattern. Example.
3. Threshold. Entailment cutoff for the decision rule. Reason based on calibration.
4. Evaluation. Accuracy on held-out labeled set, hypothesis-only baseline, adversarial subset.

Refuse to ship zero-shot classification without a 100-example labeled sanity check. Refuse to use a sentence-level NLI model on document-length premises. Flag any claim that NLI solves hallucination — it reduces it; it does not eliminate it.
```

## Bài tập

1. **Dễ.** Chạy `facebook/bart-large-mnli` trên 20 bộ ba (premise, hypothesis, label) tự tạo, bao phủ cả ba lớp. Đo độ chính xác. Thêm các bẫy adversarial kiểu "subsequence heuristic" ("I did not eat the cake" so với "I ate the cake") và xem model có bị sập bẫy không.
2. **Trung bình.** So sánh template zero-shot `"This text is about {label}"` với `"The topic is {label}"` và `"{label}"` trên 100 tiêu đề AG News. Báo cáo mức dao động độ chính xác.
3. **Khó.** Xây một bộ kiểm tra faithfulness cho RAG: phân rã thành atomic-claim rồi chạy NLI cho từng claim. Đánh giá trên 50 câu trả lời do RAG sinh ra kèm gold context. Đo tỷ lệ false-positive và false-negative so với nhãn gán tay.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| NLI | Natural Language Inference | Phân loại 3 lớp cho quan hệ premise-hypothesis. |
| RTE | Recognizing Textual Entailment | Tên gọi cũ của NLI; cùng một bài toán. |
| Entailment | "t implies h" | Một người đọc bình thường sẽ kết luận h là đúng khi cho trước t. |
| Contradiction | "t rules out h" | Một người đọc bình thường sẽ kết luận h là sai khi cho trước t. |
| Neutral | "chưa xác định" | Không suy ra được gì từ t đến h theo chiều nào cả. |
| Zero-shot classification | NLI như một classifier | Diễn đạt các nhãn thành hypothesis, chọn nhãn có entailment cao nhất. |
| Faithfulness | Câu trả lời có được hỗ trợ không? | NLI áp dụng trên (context được truy xuất, câu trả lời được sinh ra). |

## Đọc thêm

- [Bowman et al. (2015). A large annotated corpus for learning natural language inference](https://arxiv.org/abs/1508.05326) - SNLI.
- [Williams, Nangia, Bowman (2017). A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference](https://arxiv.org/abs/1704.05426) - MultiNLI.
- [Nie et al. (2019). Adversarial NLI](https://arxiv.org/abs/1910.14599) - benchmark ANLI.
- [Yin, Hay, Roth (2019). Benchmarking Zero-shot Text Classification](https://arxiv.org/abs/1909.00161) - NLI-as-classifier.
- [He et al. (2021). DeBERTa: Decoding-enhanced BERT with Disentangled Attention](https://arxiv.org/abs/2006.03654) - trụ cột NLI năm 2026.
