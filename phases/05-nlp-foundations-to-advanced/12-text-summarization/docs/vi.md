# Tóm tắt văn bản (Text Summarization)

> Hệ thống extractive cho bạn biết văn bản đã nói gì. Hệ thống abstractive cho bạn biết tác giả muốn nói gì. Hai bài toán khác nhau, hai kiểu lỗi khác nhau.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 5 · 02 (BoW + TF-IDF), Phase 5 · 11 (Machine Translation)
**Thời gian:** ~75 phút

## Vấn đề

Một bài báo dài 2.000 từ xuất hiện trên feed của bạn. Bạn cần 120 từ để nắm được nội dung chính. Bạn có thể chọn ra ba câu quan trọng nhất trong bài (extractive), hoặc viết lại nội dung bằng lời văn của riêng mình (abstractive). Cả hai đều được gọi là summarization, nhưng thực chất là hai bài toán hoàn toàn khác nhau.

Extractive summarization là một bài toán ranking. Chấm điểm từng câu, trả về top-`k` câu cao điểm nhất. Output luôn đúng ngữ pháp vì nó được lấy nguyên văn từ nguồn. Rủi ro là bỏ sót nội dung quan trọng bị phân tán rải rác trong bài viết.

Abstractive summarization là một bài toán generation. Một transformer sinh ra văn bản mới dựa trên input. Output trôi chảy và súc tích hơn, nhưng có thể hallucinate ra những sự kiện không hề có trong nguồn. Rủi ro ở đây là sự bịa đặt đầy tự tin.

Bài học này sẽ xây dựng cả hai cách tiếp cận, cùng với kiểu lỗi đặc trưng của từng cách.

## Khái niệm

![Extractive TextRank vs abstractive transformer](../assets/summarization.svg)

**Extractive.** Coi bài viết như một đồ thị (graph) trong đó các node là câu và các cạnh (edge) là độ tương đồng giữa các câu. Chạy PageRank (hoặc một thuật toán tương tự) trên đồ thị này để chấm điểm câu dựa trên mức độ "kết nối" của nó với phần còn lại. Những câu điểm cao nhất chính là bản tóm tắt. Cách triển khai kinh điển là **TextRank** (Mihalcea và Tarau, 2004).

**Abstractive.** Fine-tune một transformer encoder-decoder (BART, T5, Pegasus) trên các cặp document-summary. Khi inference, model đọc document và sinh ra summary từng token một thông qua cross-attention. Đặc biệt, Pegasus sử dụng một pretraining objective gọi là gap-sentence, giúp nó làm summarization rất tốt ngay cả khi chỉ fine-tune ít.

Đánh giá bằng **ROUGE** (Recall-Oriented Understudy for Gisting Evaluation). ROUGE-1 và ROUGE-2 đo độ trùng lặp unigram và bigram. ROUGE-L đo longest common subsequence. Điểm càng cao càng tốt, nhưng 40 ROUGE-L đã được coi là "tốt" còn 50 là "xuất sắc". Hầu như mọi paper đều báo cáo cả ba chỉ số này. Dùng package `rouge-score`.

## Xây dựng

### Bước 1: TextRank (extractive)

```python
import math
import re
from collections import Counter


def sentence_split(text):
    return re.split(r"(?<=[.!?])\s+", text.strip())


def similarity(s1, s2):
    w1 = Counter(s1.lower().split())
    w2 = Counter(s2.lower().split())
    intersection = sum((w1 & w2).values())
    denom = math.log(len(w1) + 1) + math.log(len(w2) + 1)
    if denom == 0:
        return 0.0
    return intersection / denom


def textrank(text, top_k=3, damping=0.85, iterations=50, epsilon=1e-4):
    sentences = sentence_split(text)
    n = len(sentences)
    if n <= top_k:
        return sentences

    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                sim[i][j] = similarity(sentences[i], sentences[j])

    scores = [1.0] * n
    for _ in range(iterations):
        new_scores = [1 - damping] * n
        for i in range(n):
            total_out = sum(sim[i]) or 1e-9
            for j in range(n):
                if sim[i][j] > 0:
                    new_scores[j] += damping * sim[i][j] / total_out * scores[i]
        if max(abs(s - ns) for s, ns in zip(scores, new_scores)) < epsilon:
            scores = new_scores
            break
        scores = new_scores

    ranked = sorted(range(n), key=lambda k: scores[k], reverse=True)[:top_k]
    ranked.sort()
    return [sentences[i] for i in ranked]
```

Có hai điểm đáng nói. Hàm similarity dùng độ trùng lặp từ được chuẩn hóa theo log, đây chính là biến thể TextRank nguyên bản. Cosine similarity của vector TF-IDF cũng hoạt động tốt. Damping factor 0.85 và số lần iteration là các giá trị mặc định của PageRank.

### Bước 2: Abstractive với BART

```python
from transformers import pipeline

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

article = """(long news article text)"""

summary = summarizer(article, max_length=120, min_length=60, do_sample=False)
print(summary[0]["summary_text"])
```

BART-large-CNN được fine-tune trên corpus CNN/DailyMail. Nó tạo ra các bản tóm tắt theo phong cách tin tức ngay khi dùng out-of-the-box. Với các domain khác (bài báo khoa học, hội thoại, pháp lý), hãy dùng checkpoint Pegasus tương ứng hoặc fine-tune trên dữ liệu của riêng bạn.

### Bước 3: Đánh giá bằng ROUGE

```python
from rouge_score import rouge_scorer

scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
scores = scorer.score(reference_summary, generated_summary)
print({k: round(v.fmeasure, 3) for k, v in scores.items()})
```

Luôn dùng stemming. Nếu không, "running" và "run" sẽ bị tính là hai từ khác nhau và ROUGE sẽ đếm thiếu.

### Ngoài ROUGE (đánh giá summarization năm 2026)

ROUGE đã là metric summarization thống trị suốt hai mươi năm, nhưng đến năm 2026 nó không còn đủ nếu dùng một mình. Một meta-analysis quy mô lớn về các paper NLG cho thấy:

- **BERTScore** (độ tương đồng dựa trên contextual embedding) đã dần được ưa chuộng từ 2023 và giờ thường được báo cáo song song với ROUGE trong hầu hết các paper summarization.
- **BARTScore** coi việc đánh giá như một bài toán generation: chấm điểm summary dựa trên xác suất mà một BART đã pretrain gán cho nó khi biết trước nguồn.
- **MoverScore** (Earth Mover's Distance trên contextual embedding) đã đứng đầu các benchmark summarization năm 2025 vì nó nắm bắt độ trùng lặp ngữ nghĩa tốt hơn ROUGE.
- **FactCC** và các phương pháp **QA-based faithfulness** phổ biến trong giai đoạn 2021-2023, nay thường được thay thế bằng **G-Eval** (một chuỗi prompt GPT-4 chấm điểm coherence, consistency, fluency, relevance bằng chain-of-thought reasoning).
- **G-Eval** và các phương pháp LLM-judge tương tự khớp với đánh giá của con người khoảng 80% thời gian, khi rubric được thiết kế tốt.

Khuyến nghị cho production: báo cáo ROUGE-L để so sánh với các kết quả cũ, BERTScore cho độ trùng lặp ngữ nghĩa, G-Eval cho coherence và factuality. Hiệu chỉnh (calibrate) dựa trên 50-100 bản tóm tắt được con người gán nhãn.

### Bước 4: Vấn đề factuality

Các bản tóm tắt abstractive dễ bị hallucination. Bản tóm tắt extractive có rủi ro hallucination thấp hơn nhiều vì output được lấy nguyên văn từ nguồn, dù vẫn có thể gây hiểu lầm nếu các câu nguồn bị tách khỏi ngữ cảnh, đã lỗi thời, hoặc bị trích dẫn sai thứ tự. Đây chính là lý do lớn nhất khiến các hệ thống production vẫn ưu tiên phương pháp extractive cho nội dung liên quan đến compliance.

Các kiểu hallucination cần gọi tên:

- **Entity swap.** Nguồn ghi "John Smith." Summary ghi "John Brown."
- **Number drift.** Nguồn ghi "25.000." Summary ghi "25 triệu."
- **Polarity flip.** Nguồn ghi "từ chối đề nghị." Summary ghi "chấp nhận đề nghị."
- **Fact invention.** Nguồn không hề nhắc đến CEO. Summary lại nói CEO đã phê duyệt.

Các phương pháp đánh giá hiệu quả:

- **FactCC.** Một bộ phân loại nhị phân được huấn luyện trên quan hệ entailment giữa câu nguồn và câu summary. Dự đoán factual/not-factual.
- **QA-based factuality.** Đặt câu hỏi cho một QA model mà câu trả lời nằm trong nguồn. Nếu summary ủng hộ một câu trả lời khác, gắn cờ cảnh báo.
- **Entity-level F1.** So sánh các named entity trong nguồn và trong summary. Những entity chỉ xuất hiện trong summary là đáng ngờ.

Với bất kỳ nội dung nào hướng đến người dùng cuối mà factuality là yếu tố quan trọng (tin tức, y tế, pháp lý, tài chính), extractive là lựa chọn mặc định an toàn hơn. Abstractive cần có một bước kiểm tra factuality trong quy trình.

## Ứng dụng thực tế

Bộ công cụ năm 2026:

| Trường hợp sử dụng | Khuyến nghị |
|---------|-------------|
| Tin tức, tóm tắt 3-5 câu, tiếng Anh | `facebook/bart-large-cnn` |
| Bài báo khoa học | `google/pegasus-pubmed` hoặc T5 đã tune |
| Multi-document, dạng dài | Bất kỳ LLM nào có context 32k+ token, dùng qua prompt |
| Tóm tắt hội thoại (dialog) | `philschmid/bart-large-cnn-samsum` |
| Extractive, rủi ro hallucination thấp theo bản chất | TextRank hoặc LSA / LexRank của `sumy` |

Các LLM có context dài thường vượt qua các model chuyên biệt vào năm 2026 khi compute không phải là ràng buộc. Đánh đổi nằm ở chi phí và khả năng tái lập kết quả (reproducibility); các model chuyên biệt cho output nhất quán hơn.

## Triển khai

Lưu thành `outputs/skill-summary-picker.md`:

```markdown
---
name: summary-picker
description: Pick extractive or abstractive, named library, factuality check.
version: 1.0.0
phase: 5
lesson: 12
tags: [nlp, summarization]
---

Given a task (document type, compliance requirement, length, compute budget), output:

1. Approach. Extractive or abstractive. Explain in one sentence why.
2. Starting model / library. Name it. `sumy.TextRankSummarizer`, `facebook/bart-large-cnn`, `google/pegasus-pubmed`, or an LLM prompt.
3. Evaluation plan. ROUGE-1, ROUGE-2, ROUGE-L (use rouge-score with stemming). Plus factuality check if abstractive.
4. One failure mode to probe. Entity swap is the most common in abstractive news summarization; flag samples where source entities do not appear in summary.

Refuse abstractive summarization for medical, legal, financial, or regulated content without a factuality gate. Flag input over the model's context window as needing chunked map-reduce summarization (not just truncation).
```

## Bài tập

1. **Dễ.** Chạy TextRank trên 5 bài báo. So sánh top-3 câu với một bản tóm tắt tham chiếu. Đo ROUGE-L. Bạn sẽ thấy khoảng 30-45 ROUGE-L trên các bài viết kiểu CNN/DailyMail.
2. **Trung bình.** Triển khai factuality ở mức entity: trích xuất named entity từ nguồn và summary (spaCy), tính recall của các entity nguồn xuất hiện trong summary và precision của các entity trong summary so với nguồn. Precision cao và recall thấp nghĩa là an toàn nhưng ngắn gọn quá mức; precision thấp nghĩa là có entity bị hallucinate.
3. **Khó.** So sánh BART-large-CNN với một LLM (Claude hoặc GPT-4) trên 50 bài báo CNN/DailyMail. Báo cáo ROUGE-L, factuality (theo entity F1), và chi phí trên mỗi bản tóm tắt. Ghi lại trường hợp nào mỗi phương pháp thắng thế.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Extractive | Chọn câu | Trả về các câu nguyên văn từ nguồn. Không bao giờ hallucinate. |
| Abstractive | Viết lại | Sinh ra văn bản mới dựa trên nguồn. Có thể hallucinate. |
| ROUGE | Metric tóm tắt | Độ trùng lặp N-gram / LCS giữa output của hệ thống và bản tham chiếu. |
| TextRank | Extractive dựa trên đồ thị | PageRank trên đồ thị độ tương đồng giữa các câu. |
| Factuality | Có đúng không | Liệu các nội dung trong summary có được nguồn hỗ trợ hay không. |
| Hallucination | Nội dung bịa đặt | Nội dung trong summary mà nguồn không hề hỗ trợ. |

## Đọc thêm

- [Mihalcea và Tarau (2004). TextRank: Bringing Order into Texts](https://aclanthology.org/W04-3252/), paper kinh điển về extractive.
- [Lewis và cộng sự (2019). BART: Denoising Sequence-to-Sequence Pre-training](https://arxiv.org/abs/1910.13461), paper về BART.
- [Zhang và cộng sự (2019). PEGASUS: Pre-training with Extracted Gap-sentences](https://arxiv.org/abs/1912.08777), Pegasus và gap-sentence objective.
- [Lin (2004). ROUGE: A Package for Automatic Evaluation of Summaries](https://aclanthology.org/W04-1013/), paper về ROUGE.
- [Maynez và cộng sự (2020). On Faithfulness and Factuality in Abstractive Summarization](https://arxiv.org/abs/2005.00661), paper tổng quan về factuality.
