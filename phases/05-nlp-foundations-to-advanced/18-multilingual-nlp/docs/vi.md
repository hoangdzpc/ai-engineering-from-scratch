# Multilingual NLP

> Một model, hơn 100 ngôn ngữ, gần như zero training data cho phần lớn trong số đó. Cross-lingual transfer là phép màu thực tiễn của thập niên 2020.

**Loại:** Learn
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 5 · 04 (GloVe, FastText, Subword), Phase 5 · 11 (Machine Translation)
**Thời gian:** ~45 phút

## Vấn đề

Tiếng Anh có hàng tỷ ví dụ đã gán nhãn. Tiếng Urdu chỉ có vài nghìn. Tiếng Maithili gần như không có gì. Bất kỳ hệ thống NLP thực tế nào phục vụ người dùng toàn cầu đều phải hoạt động tốt trên phần đuôi dài (long tail) của các ngôn ngữ không có sẵn training data cho từng task cụ thể.

Multilingual model giải quyết vấn đề này bằng cách huấn luyện một model duy nhất trên nhiều ngôn ngữ cùng lúc. Representation dùng chung cho phép model chuyển giao (transfer) các kỹ năng học được ở ngôn ngữ giàu tài nguyên (high-resource) sang ngôn ngữ ít tài nguyên (low-resource). Fine-tune model trên bài toán sentiment analysis tiếng Anh, và nó cho ra dự đoán sentiment khá tốt trên tiếng Urdu ngay từ đầu, không cần huấn luyện thêm. Đó chính là zero-shot cross-lingual transfer, và nó đã thay đổi hoàn toàn cách NLP được triển khai ra toàn thế giới.

Bài học này chỉ ra các đánh đổi (tradeoffs), các model kinh điển, và một quyết định thường khiến các đội mới làm việc với multilingual bị vấp: chọn ngôn ngữ nguồn (source language) cho việc transfer.

## Khái niệm

![Cross-lingual transfer via shared multilingual embedding space](../assets/multilingual.svg)

**Vocabulary dùng chung.** Multilingual model sử dụng tokenizer kiểu SentencePiece hoặc WordPiece được huấn luyện trên văn bản của tất cả ngôn ngữ mục tiêu. Vocabulary được chia sẻ chung: cùng một subword unit đại diện cho cùng một morpheme ở các ngôn ngữ có liên quan. `anti-` trong tiếng Anh và tiếng Ý nhận cùng một token.

**Representation dùng chung.** Một transformer được pretrain bằng masked language modeling trên nhiều ngôn ngữ sẽ học được rằng các câu có ý nghĩa tương đồng ở các ngôn ngữ khác nhau tạo ra hidden state tương tự nhau. mBERT, XLM-R, và NLLB đều thể hiện điều này. Embedding của "cat" trong tiếng Anh nằm gần "chat" trong tiếng Pháp và "gato" trong tiếng Tây Ban Nha, và embedding của cả câu cũng vậy.

**Zero-shot transfer.** Fine-tune model trên dữ liệu đã gán nhãn ở một ngôn ngữ (thường là tiếng Anh). Khi inference, chạy nó trên bất kỳ ngôn ngữ nào khác mà model hỗ trợ. Không cần nhãn ở ngôn ngữ mục tiêu. Kết quả rất tốt với các ngôn ngữ có quan hệ họ hàng gần về mặt loại hình (typologically related), và kém hơn với các ngôn ngữ xa nhau.

**Few-shot fine-tuning.** Thêm 100-500 ví dụ đã gán nhãn ở ngôn ngữ mục tiêu. Độ chính xác nhảy vọt lên 95-98% so với baseline tiếng Anh trên các task classification. Đây là đòn bẩy hiệu quả về chi phí nhất trong multilingual NLP.

## Các model

| Model | Năm | Phạm vi | Ghi chú |
|-------|------|----------|-------|
| mBERT | 2018 | 104 ngôn ngữ | Huấn luyện trên Wikipedia. LM đa ngôn ngữ thực dụng đầu tiên. Yếu ở ngôn ngữ low-resource. |
| XLM-R | 2019 | 100 ngôn ngữ | Huấn luyện trên CommonCrawl (lớn hơn nhiều so với Wikipedia). Thiết lập baseline cross-lingual. Bản Base 270M, Large 550M. |
| XLM-V | 2023 | 100 ngôn ngữ | XLM-R với vocabulary 1 triệu token (so với 250 nghìn). Tốt hơn ở low-resource. |
| mT5 | 2020 | 101 ngôn ngữ | Kiến trúc T5 cho sinh văn bản đa ngôn ngữ. |
| NLLB-200 | 2022 | 200 ngôn ngữ | Model dịch của Meta, bao gồm 55 ngôn ngữ low-resource. |
| BLOOM | 2022 | 46 ngôn ngữ + 13 ngôn ngữ lập trình | LLM mở 176B tham số được huấn luyện đa ngôn ngữ. |
| Aya-23 | 2024 | 23 ngôn ngữ | LLM đa ngôn ngữ của Cohere. Mạnh về tiếng Ả Rập, Hindi, Swahili. |

Chọn theo use case. Classification hoạt động tốt với XLM-R-base như một lựa chọn mặc định hợp lý. Các task sinh văn bản (generation) cần mT5 hoặc NLLB tùy theo là dịch (translation) hay sinh mở (open generation). Công việc kiểu LLM thì kết hợp với Aya-23 hoặc Claude cùng multilingual prompting rõ ràng.

## Quyết định chọn ngôn ngữ nguồn (nghiên cứu 2026)

Hầu hết các đội mặc định chọn tiếng Anh làm ngôn ngữ nguồn để fine-tune. Nghiên cứu gần đây (2026) cho thấy điều này thường sai.

Độ tương đồng ngôn ngữ (language similarity) dự đoán chất lượng transfer tốt hơn kích thước corpus thô. Với các ngôn ngữ mục tiêu thuộc nhóm Slavic, tiếng Đức hoặc tiếng Nga thường vượt trội hơn tiếng Anh. Với các ngôn ngữ mục tiêu thuộc nhóm Indic, tiếng Hindi thường vượt trội hơn tiếng Anh. Chỉ số tương đồng **qWALS** (2026, dựa trên các đặc trưng của World Atlas of Language Structures) định lượng điều này. **LANGRANK** (Lin và cộng sự, ACL 2019) là một phương pháp riêng biệt, ra đời sớm hơn, xếp hạng các ngôn ngữ nguồn ứng viên dựa trên sự kết hợp giữa độ tương đồng ngôn ngữ học, kích thước corpus, và quan hệ họ hàng ngôn ngữ (genetic relatedness).

Quy tắc thực dụng: nếu ngôn ngữ mục tiêu của bạn có một ngôn ngữ họ hàng gần về loại hình và giàu tài nguyên, hãy thử fine-tune trên ngôn ngữ đó trước, rồi so sánh với việc fine-tune trên tiếng Anh.

## Thực hành

### Bước 1: zero-shot cross-lingual classification

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tok = AutoTokenizer.from_pretrained("joeddav/xlm-roberta-large-xnli")
model = AutoModelForSequenceClassification.from_pretrained("joeddav/xlm-roberta-large-xnli")


def classify(text, candidate_labels, hypothesis_template="This text is about {}."):
    scores = {}
    for label in candidate_labels:
        hypothesis = hypothesis_template.format(label)
        inputs = tok(text, hypothesis, return_tensors="pt", truncation=True)
        with torch.no_grad():
            logits = model(**inputs).logits[0]
        entail_score = torch.softmax(logits, dim=-1)[2].item()
        scores[label] = entail_score
    return dict(sorted(scores.items(), key=lambda x: -x[1]))


print(classify("I love this product!", ["positive", "negative", "neutral"]))
print(classify("मुझे यह उत्पाद पसंद है!", ["positive", "negative", "neutral"]))
print(classify("J'adore ce produit !", ["positive", "negative", "neutral"]))
```

Một model, ba ngôn ngữ, cùng một API. XLM-R được huấn luyện trên dữ liệu NLI transfer tốt sang classification thông qua thủ thuật entailment.

### Bước 2: không gian embedding đa ngôn ngữ

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

pairs = [
    ("The cat is sleeping.", "Le chat dort."),
    ("The cat is sleeping.", "El gato está durmiendo."),
    ("The cat is sleeping.", "Die Katze schläft."),
    ("The cat is sleeping.", "The dog is barking."),
]

for eng, other in pairs:
    emb_eng = model.encode([eng], normalize_embeddings=True)[0]
    emb_other = model.encode([other], normalize_embeddings=True)[0]
    sim = float(np.dot(emb_eng, emb_other))
    print(f"  {eng!r} <-> {other!r}: cos={sim:.3f}")
```

Các bản dịch rơi vào vị trí gần nhau trong không gian embedding. Một câu tiếng Anh khác sẽ rơi xa hơn. Đây chính là điều làm cho cross-lingual retrieval, clustering, và similarity hoạt động được.

### Bước 3: chiến lược few-shot fine-tuning

```python
from transformers import TrainingArguments, Trainer
from datasets import Dataset


def few_shot_finetune(base_model, base_tokenizer, examples):
    ds = Dataset.from_list(examples)

    def tokenize_fn(ex):
        out = base_tokenizer(ex["text"], truncation=True, max_length=128)
        out["labels"] = ex["label"]
        return out

    ds = ds.map(tokenize_fn)
    args = TrainingArguments(
        output_dir="out",
        per_device_train_batch_size=8,
        num_train_epochs=5,
        learning_rate=2e-5,
        save_strategy="no",
    )
    trainer = Trainer(model=base_model, args=args, train_dataset=ds)
    trainer.train()
    return base_model
```

Với 100-500 ví dụ ở ngôn ngữ mục tiêu, `num_train_epochs=5` và `learning_rate=2e-5` là các giá trị mặc định an toàn. Learning rate cao hơn sẽ khiến sự căn chỉnh đa ngôn ngữ (multilingual alignment) sụp đổ và bạn sẽ có một model chỉ hoạt động tốt với tiếng Anh.

## Cách đánh giá thực sự hiệu quả

- **Độ chính xác theo từng ngôn ngữ trên tập held-out.** Không gộp chung (aggregated). Số liệu gộp che giấu phần đuôi dài (long tail).
- **So sánh với baseline đơn ngữ (monolingual).** Với các ngôn ngữ có đủ dữ liệu, một model đơn ngữ huấn luyện từ đầu đôi khi vượt trội hơn model đa ngôn ngữ. Hãy kiểm tra.
- **Kiểm tra ở cấp độ entity.** Named entity trong ngôn ngữ mục tiêu. Multilingual model thường có khả năng tokenize yếu với các script xa với chữ Latin.
- **Tính nhất quán cross-lingual.** Cùng một ý nghĩa ở hai ngôn ngữ nên cho ra cùng một dự đoán. Đo khoảng cách (gap) này.

## Ứng dụng

Bộ công cụ năm 2026:

| Task | Đề xuất |
|-----|-------------|
| Classification, 100 ngôn ngữ | XLM-R-base (~270M) đã fine-tune |
| Zero-shot text classification | `joeddav/xlm-roberta-large-xnli` |
| Multilingual sentence embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Translation, 200 ngôn ngữ | `facebook/nllb-200-distilled-600M` (xem bài 11) |
| Generative multilingual | Claude, GPT-4, Aya-23, mT5-XXL |
| Low-resource language NLP | XLM-V hoặc fine-tune theo domain cụ thể trên ngôn ngữ họ hàng giàu tài nguyên |

Luôn dành ngân sách cho việc fine-tune ở ngôn ngữ mục tiêu nếu hiệu năng thực sự quan trọng. Zero-shot chỉ là điểm khởi đầu, không phải câu trả lời cuối cùng.

### Cái giá của tokenization (điều gì sai với các ngôn ngữ low-resource)

Multilingual model dùng chung một tokenizer cho tất cả ngôn ngữ của nó. Vocabulary đó được huấn luyện trên một corpus bị chi phối bởi tiếng Anh, Pháp, Tây Ban Nha, Trung Quốc, Đức. Với bất kỳ ngôn ngữ nào nằm ngoài nhóm chiếm ưu thế đó, ba "khoản thuế" âm thầm cộng dồn lại:

- **Thuế fertility.** Văn bản ngôn ngữ low-resource bị tokenize thành số token trên mỗi từ nhiều hơn hẳn so với tiếng Anh. Một câu tiếng Hindi có thể cần gấp 3-5 lần số token so với câu tiếng Anh tương đương. Mức 3-5 lần đó ngốn hết context window, hiệu quả huấn luyện, và latency của bạn.
- **Thuế phục hồi biến thể (variant recovery).** Mỗi lỗi gõ, biến thể dấu (diacritic), sự không khớp trong Unicode normalization, hoặc biến thể chữ hoa/chữ thường đều trở thành một chuỗi hoàn toàn không liên quan trong không gian embedding, kiểu cold-start. Model không thể học được các mối tương ứng về chính tả (orthographic correspondences) mà một người bản ngữ coi là hiển nhiên.
- **Thuế tràn dung lượng (capacity spillover).** Hai loại thuế trên tiêu tốn các vị trí context, độ sâu layer, và các chiều embedding. Phần còn lại dành cho việc suy luận thực sự nhỏ hơn hẳn so với những gì một ngôn ngữ giàu tài nguyên nhận được từ cùng một model.

Triệu chứng thực tế: model của bạn huấn luyện bình thường trên tiếng Hindi, đường loss trông đúng, eval perplexity trông hợp lý, nhưng output sản xuất lại sai một cách tinh vi. Hình thái học (morphology) sụp đổ giữa câu. Các biến cách (inflection) hiếm không thể phục hồi. **Bạn không thể giải quyết một tokenizer bị hỏng chỉ bằng cách tăng quy mô dữ liệu.**

Cách giảm thiểu: chọn một tokenizer có độ bao phủ tốt cho ngôn ngữ mục tiêu của bạn (vocabulary 1 triệu token của XLM-V là một cách khắc phục trực tiếp); kiểm tra fertility của tokenization trên văn bản held-out của ngôn ngữ mục tiêu trước khi huấn luyện; sử dụng byte-level fallback (SentencePiece với `byte_fallback=True`, hoặc byte-level BPE kiểu GPT-2) cho các script thuộc phần đuôi dài thực sự, để không có gì bị OOV (out-of-vocabulary).

## Triển khai

Lưu thành `outputs/skill-multilingual-picker.md`:

```markdown
---
name: multilingual-picker
description: Pick source language, target model, and evaluation plan for a multilingual NLP task.
version: 1.0.0
phase: 5
lesson: 18
tags: [nlp, multilingual, cross-lingual]
---

Given requirements (target languages, task type, available labeled data per language), output:

1. Source language for fine-tuning. Default English; check LANGRANK or qWALS if target language has a typologically close high-resource language.
2. Base model. XLM-R (classification), mT5 (generation), NLLB (translation), Aya-23 (generative LLM).
3. Few-shot budget. Start with 100-500 target-language examples if available. Zero-shot only if labeling is infeasible.
4. Evaluation plan. Per-language accuracy (not aggregate), cross-lingual consistency, entity-level F1 on non-Latin scripts.

Refuse to ship a multilingual model without per-language evaluation — aggregate metrics hide long-tail failures. Flag scripts with low tokenization coverage (Amharic, Tigrinya, many African languages) as needing a model with byte-fallback (SentencePiece with byte_fallback=True, or byte-level tokenizer like GPT-2).
```

## Bài tập

1. **Dễ.** Chạy pipeline zero-shot classification trên 10 câu cho mỗi ngôn ngữ trong số tiếng Anh, Pháp, Hindi, và Ả Rập. Báo cáo độ chính xác cho từng ngôn ngữ. Bạn sẽ thấy tiếng Pháp mạnh, tiếng Hindi khá, tiếng Ả Rập không ổn định.
2. **Trung bình.** Dùng `paraphrase-multilingual-MiniLM-L12-v2` để xây dựng một cross-lingual retriever trên một corpus nhỏ pha trộn nhiều ngôn ngữ. Truy vấn bằng tiếng Anh, lấy về tài liệu ở bất kỳ ngôn ngữ nào. Đo recall@5.
3. **Khó.** So sánh việc fine-tune với nguồn là tiếng Anh và nguồn là tiếng Hindi cho một task classification tiếng Hindi. Dùng 500 ví dụ ở ngôn ngữ mục tiêu để few-shot fine-tune ở cả hai trường hợp. Báo cáo nguồn nào cho độ chính xác tiếng Hindi tốt hơn và tốt hơn bao nhiêu. Đây chính là luận điểm của LANGRANK thu nhỏ.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Multilingual model | Một model, nhiều ngôn ngữ | Vocabulary và tham số được chia sẻ chung giữa các ngôn ngữ. |
| Cross-lingual transfer | Huấn luyện trên một ngôn ngữ, chạy trên ngôn ngữ khác | Fine-tune trên ngôn ngữ nguồn, đánh giá trên ngôn ngữ mục tiêu mà không cần nhãn ở ngôn ngữ mục tiêu. |
| Zero-shot | Không có nhãn ở ngôn ngữ mục tiêu | Transfer mà không cần fine-tune trên ngôn ngữ mục tiêu. |
| Few-shot | Nhãn ở ngôn ngữ mục tiêu với số lượng nhỏ | 100-500 ví dụ ở ngôn ngữ mục tiêu dùng để fine-tune. |
| mBERT | LM đa ngôn ngữ đầu tiên | BERT hỗ trợ 104 ngôn ngữ, pretrain trên Wikipedia. |
| XLM-R | Baseline cross-lingual chuẩn | RoBERTa hỗ trợ 100 ngôn ngữ, pretrain trên CommonCrawl. |
| NLLB | MT 200 ngôn ngữ của Meta | No Language Left Behind. Bao gồm 55 ngôn ngữ low-resource. |

## Đọc thêm

- [Conneau et al. (2019). Unsupervised Cross-lingual Representation Learning at Scale](https://arxiv.org/abs/1911.02116) , bài báo về XLM-R.
- [Pires, Schlinger, Garrette (2019). How Multilingual is Multilingual BERT?](https://arxiv.org/abs/1906.01502) , bài phân tích khởi đầu cho hướng nghiên cứu cross-lingual transfer.
- [Costa-jussà et al. (2022). No Language Left Behind](https://arxiv.org/abs/2207.04672) , bài báo về NLLB-200.
- [Üstün et al. (2024). Aya Model: An Instruction Finetuned Open-Access Multilingual Language Model](https://arxiv.org/abs/2402.07827) , bài báo về Aya, LLM đa ngôn ngữ của Cohere.
- [Language Similarity Predicts Cross-Lingual Transfer Learning Performance (2026)](https://www.mdpi.com/2504-4990/8/3/65) , bài báo về qWALS / LANGRANK cho việc chọn ngôn ngữ nguồn.
