# Named Entity Recognition

> Trích ra các tên riêng. Nghe có vẻ dễ cho đến khi bạn phải đối mặt với ranh giới mơ hồ, entity lồng nhau, và biệt ngữ chuyên ngành.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 5 · 02 (BoW + TF-IDF), Phase 5 · 03 (Word Embeddings)
**Thời gian:** ~75 phút

## Vấn Đề

"Apple sued Google over its iPhone search deal in the US." Có năm entity: Apple (ORG), Google (ORG), iPhone (PRODUCT), search deal (có thể tính), US (GPE). Một hệ thống NER tốt sẽ trích xuất được tất cả các entity này với type chính xác. Một hệ thống tệ sẽ bỏ sót iPhone, nhầm lẫn Apple loại trái cây với Apple công ty, và gán nhãn "US" là PERSON.

NER là bộ phận lao động chính đứng sau mọi pipeline trích xuất có cấu trúc. Phân tích CV, quét log tuân thủ, ẩn danh hồ sơ y tế, hiểu truy vấn tìm kiếm, làm căn cứ cho câu trả lời của chatbot. Bạn hiếm khi thấy nó trực tiếp, nhưng luôn phụ thuộc vào nó.

Bài học này đi qua con đường cổ điển (rule-based, HMM, CRF) rồi đến con đường hiện đại (BiLSTM-CRF, sau đó là transformer). Mỗi bước giải quyết một hạn chế cụ thể của bước trước đó. Chính cái pattern đó là bài học.

## Khái Niệm

**BIO tagging** (hay BILOU) biến việc trích xuất entity thành bài toán gán nhãn chuỗi (sequence labeling). Gán nhãn cho mỗi token là `B-TYPE` (bắt đầu entity), `I-TYPE` (bên trong entity), hoặc `O` (nằm ngoài mọi entity).

```
Apple    B-ORG
sued     O
Google   B-ORG
over     O
its      O
iPhone   B-PRODUCT
search   O
deal     O
in       O
the      O
US       B-GPE
.        O
```

Các entity đa token nối chuỗi với nhau: `New B-GPE`, `York I-GPE`, `City I-GPE`. Một model hiểu được BIO có thể trích xuất các span bất kỳ.

Tiến trình phát triển kiến trúc:

- **Rule-based.** Regex + tra cứu gazetteer. Precision cao trên các entity đã biết, coverage bằng không với entity mới.
- **HMM.** Hidden Markov Model. Xác suất phát xạ (emission probability) của token cho trước tag, xác suất chuyển tiếp (transition probability) giữa tag với tag. Giải mã bằng Viterbi. Được train trên dữ liệu đã gán nhãn.
- **CRF.** Conditional Random Field. Giống HMM nhưng là discriminative, nên bạn có thể trộn các feature tùy ý (word shape, viết hoa, các từ lân cận). Vẫn là công cụ sản xuất cổ điển được dùng vào năm 2026 cho các triển khai ít tài nguyên (low-resource).
- **BiLSTM-CRF.** Feature neural thay cho feature thủ công. LSTM đọc câu theo cả hai chiều, lớp CRF ở trên đảm bảo chuỗi tag nhất quán.
- **Transformer-based.** Fine-tune BERT với một token-classification head. Độ chính xác tốt nhất. Chi phí tính toán nhiều nhất.

```figure
ner-bio-tagging
```

## Xây Dựng

### Bước 1: Các hàm hỗ trợ BIO tagging

```python
def spans_to_bio(tokens, spans):
    labels = ["O"] * len(tokens)
    for start, end, label in spans:
        labels[start] = f"B-{label}"
        for i in range(start + 1, end):
            labels[i] = f"I-{label}"
    return labels


def bio_to_spans(tokens, labels):
    spans = []
    current = None
    for i, label in enumerate(labels):
        if label.startswith("B-"):
            if current:
                spans.append(current)
            current = (i, i + 1, label[2:])
        elif label.startswith("I-") and current and current[2] == label[2:]:
            current = (current[0], i + 1, current[2])
        else:
            if current:
                spans.append(current)
                current = None
    if current:
        spans.append(current)
    return spans
```

```python
>>> tokens = ["Apple", "sued", "Google", "over", "iPhone", "sales", "."]
>>> labels = ["B-ORG", "O", "B-ORG", "O", "B-PRODUCT", "O", "O"]
>>> bio_to_spans(tokens, labels)
[(0, 1, 'ORG'), (2, 3, 'ORG'), (4, 5, 'PRODUCT')]
```

### Bước 2: Feature thủ công

Với NER cổ điển (non-neural), feature là yếu tố quyết định cuộc chơi. Một số feature hữu ích:

```python
def token_features(token, prev_token, next_token):
    return {
        "lower": token.lower(),
        "is_upper": token.isupper(),
        "is_title": token.istitle(),
        "has_digit": any(c.isdigit() for c in token),
        "suffix_3": token[-3:].lower(),
        "shape": word_shape(token),
        "prev_lower": prev_token.lower() if prev_token else "<BOS>",
        "next_lower": next_token.lower() if next_token else "<EOS>",
    }


def word_shape(word):
    out = []
    for c in word:
        if c.isupper():
            out.append("X")
        elif c.islower():
            out.append("x")
        elif c.isdigit():
            out.append("d")
        else:
            out.append(c)
    return "".join(out)
```

`word_shape("iPhone")` trả về `xXxxxx`. `word_shape("USA-2024")` trả về `XXX-dddd`. Các pattern viết hoa mang tín hiệu mạnh cho danh từ riêng.

### Bước 3: Baseline rule-based + dictionary đơn giản

```python
ORG_GAZETTEER = {"Apple", "Google", "Microsoft", "OpenAI", "Meta", "Amazon", "Netflix"}
GPE_GAZETTEER = {"US", "USA", "UK", "India", "Germany", "France"}
PRODUCT_GAZETTEER = {"iPhone", "Android", "Windows", "ChatGPT", "Claude"}


def rule_based_ner(tokens):
    labels = []
    for token in tokens:
        if token in ORG_GAZETTEER:
            labels.append("B-ORG")
        elif token in GPE_GAZETTEER:
            labels.append("B-GPE")
        elif token in PRODUCT_GAZETTEER:
            labels.append("B-PRODUCT")
        else:
            labels.append("O")
    return labels
```

Các gazetteer trong production có hàng triệu mục được crawl từ Wikipedia và DBpedia. Coverage tốt. Nhưng khả năng phân biệt nghĩa (disambiguation, ví dụ `Apple` là công ty hay là trái cây) thì rất tệ. Đó là lý do các model thống kê chiếm ưu thế.

### Bước 4: Bước CRF (phác thảo, không phải implementation đầy đủ)

Viết CRF từ đầu trong 50 dòng sẽ không mang lại nhiều insight nếu thiếu nền tảng lý thuyết xác suất. Hãy dùng `sklearn-crfsuite` thay thế:

```python
import sklearn_crfsuite

def to_features(tokens):
    out = []
    for i, tok in enumerate(tokens):
        prev = tokens[i - 1] if i > 0 else ""
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        out.append({
            "word.lower()": tok.lower(),
            "word.isupper()": tok.isupper(),
            "word.istitle()": tok.istitle(),
            "word.isdigit()": tok.isdigit(),
            "word.suffix3": tok[-3:].lower(),
            "word.shape": word_shape(tok),
            "prev.word.lower()": prev.lower(),
            "next.word.lower()": nxt.lower(),
            "BOS": i == 0,
            "EOS": i == len(tokens) - 1,
        })
    return out


crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100, all_possible_transitions=True)
X_train = [to_features(s) for s in sentences_tokenized]
crf.fit(X_train, bio_labels_train)
```

`c1` và `c2` là hệ số regularization L1 và L2. `all_possible_transitions=True` cho phép model học rằng các chuỗi không hợp lệ (ví dụ `I-ORG` đứng sau `O`) là không có khả năng xảy ra, đó chính là cách một CRF đảm bảo tính nhất quán của BIO mà bạn không cần tự viết ràng buộc.

### Bước 5: BiLSTM-CRF thêm gì vào

Feature giờ được học chứ không thủ công nữa. Input: token embedding (GloVe hoặc fastText). LSTM đọc theo chiều trái sang phải và phải sang trái. Các hidden state được nối lại đi qua một lớp output CRF. CRF vẫn đảm bảo tính nhất quán của chuỗi tag; LSTM thay thế các feature thủ công bằng feature học được.

```python
import torch
import torch.nn as nn


class BiLSTM_CRF_Head(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_labels):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, n_labels)

    def forward(self, token_ids):
        e = self.embed(token_ids)
        h, _ = self.lstm(e)
        emissions = self.fc(h)
        return emissions
```

Với lớp CRF, dùng `torchcrf.CRF` (pip install pytorch-crf). Mức cải thiện so với CRF thủ công là đo được, nhưng nhỏ hơn bạn tưởng, trừ khi bạn có hàng chục nghìn câu đã gán nhãn.

## Sử Dụng

spaCy cung cấp sẵn NER chất lượng production.

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple sued Google over its iPhone search deal in the US.")
for ent in doc.ents:
    print(f"{ent.text:20s} {ent.label_}")
```

```
Apple                ORG
Google               ORG
iPhone               ORG
US                   GPE
```

Chú ý `iPhone` được gán nhãn `ORG` thay vì `PRODUCT`, vì model nhỏ của spaCy có coverage yếu cho product-entity. Model lớn (`en_core_web_lg`) làm tốt hơn. Model transformer (`en_core_web_trf`) còn tốt hơn nữa.

Hugging Face cho NER dựa trên BERT:

```python
from transformers import pipeline

ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
print(ner("Apple sued Google over its iPhone in the US."))
```

```
[{'entity_group': 'ORG', 'word': 'Apple', ...},
 {'entity_group': 'ORG', 'word': 'Google', ...},
 {'entity_group': 'MISC', 'word': 'iPhone', ...},
 {'entity_group': 'LOC', 'word': 'US', ...}]
```

`aggregation_strategy="simple"` gộp các token B-X, I-X liên tiếp thành một span. Nếu không dùng, bạn sẽ nhận nhãn ở mức token và phải tự gộp lại.

### NER dựa trên LLM (lựa chọn của 2026)

Zero-shot và few-shot LLM NER hiện đã cạnh tranh được với các model fine-tuned trên nhiều domain, và tốt hơn hẳn khi dữ liệu đã gán nhãn khan hiếm.

- **Zero-shot prompting.** Cung cấp cho LLM một danh sách entity type và một schema ví dụ. Yêu cầu output dạng JSON. Hoạt động ngay khi dùng ra khỏi hộp (out of the box); độ chính xác ở mức trung bình trên các domain mới.
- **Prompting kiểu ZeroTuneBio.** Phân rã task thành candidate extraction → giải thích ý nghĩa → phán đoán → kiểm tra lại. Một prompt nhiều giai đoạn (không phải one-shot) nâng độ chính xác đáng kể trên NER y sinh (biomedical). Cùng pattern này áp dụng được cho domain pháp lý, tài chính, và khoa học.
- **Dynamic prompting với RAG.** Truy xuất các ví dụ đã gán nhãn tương đồng nhất từ một tập seed đã annotate nhỏ cho mỗi lượt inference; xây dựng few-shot prompt ngay tại thời điểm chạy. Trong các benchmark năm 2026, cách này nâng F1 của GPT-4 trên NER y sinh thêm 11-12% so với static prompting.
- **Phân rã theo từng entity-type.** Với văn bản dài, một lượt gọi duy nhất trích xuất tất cả entity type cùng lúc sẽ mất recall khi độ dài văn bản tăng. Hãy chạy một lượt trích xuất riêng cho mỗi entity type. Chi phí inference cao hơn, nhưng độ chính xác cao hơn đáng kể. Đây là pattern chuẩn cho ghi chú lâm sàng và hợp đồng pháp lý.

Khuyến nghị cho production tính đến 2026: bắt đầu với một baseline LLM zero-shot trước khi thu thập dữ liệu training. Nhiều khi F1 đã đủ tốt để bạn không bao giờ cần fine-tune.

### NER cổ điển vẫn thắng ở đâu

Ngay cả khi có LLM, NER cổ điển vẫn thắng khi:

- Ngân sách độ trễ (latency budget) dưới 50ms.
- Bạn có hàng nghìn ví dụ đã gán nhãn và cần F1 trên 98%.
- Domain có một ontology ổn định, nơi một CRF hoặc BiLSTM đã pretrain chuyển giao (transfer) tốt.
- Ràng buộc quy định yêu cầu một model on-prem, không phải generative.

### NER cổ điển thất bại ở đâu

- **Domain shift.** NER được train trên CoNLL khi áp vào hợp đồng pháp lý sẽ có kết quả tệ hơn cả một gazetteer. Cần fine-tune trên domain của bạn.
- **Entity lồng nhau (nested entities).** "Bank of America Tower" đồng thời vừa là một ORG vừa là một FACILITY. BIO tiêu chuẩn không thể biểu diễn các span chồng lấn. Bạn cần nested NER (model multi-pass hoặc span-based).
- **Entity dài.** "United States Federal Deposit Insurance Corporation." Các model ở mức token đôi khi tách sai câu này. Dùng `aggregation_strategy` hoặc xử lý hậu kỳ (post-process).
- **Type thưa (sparse types).** Các nhãn NER y tế như DRUG_BRAND, ADVERSE_EVENT, DOSE. Các model general-purpose không hề biết gì về chúng. Scispacy và BioBERT là điểm khởi đầu cho trường hợp này.

## Đưa Vào Sử Dụng

Lưu lại thành `outputs/skill-ner-picker.md`:

```markdown
---
name: ner-picker
description: Pick the right NER approach for a given extraction task.
version: 1.0.0
phase: 5
lesson: 06
tags: [nlp, ner, extraction]
---

Given a task description (domain, label set, language, latency, data volume), output:

1. Approach. Rule-based + gazetteer, CRF, BiLSTM-CRF, or transformer fine-tune.
2. Starting model. Name it (spaCy model ID, Hugging Face checkpoint ID, or "custom, trained from scratch").
3. Labeling strategy. BIO, BILOU, or span-based. Justify in one sentence.
4. Evaluation. Use `seqeval`. Always report entity-level F1 (not token-level).

Refuse to recommend fine-tuning a transformer for under 500 labeled examples unless the user already has a pretrained domain model. Flag nested entities as needing span-based or multi-pass models. Require a gazetteer audit if the user mentions "production scale" and labels are unchanged from CoNLL-2003.
```

## Bài Tập

1. **Dễ.** Cài đặt `bio_to_spans` (hàm nghịch đảo của `spans_to_bio`) và xác nhận tính nhất quán round-trip trên 10 câu.
2. **Trung bình.** Train CRF sklearn-crfsuite ở trên trên bộ dữ liệu CoNLL-2003 English NER. Báo cáo F1 theo từng entity bằng `seqeval`. Kết quả điển hình: ~84 F1.
3. **Khó.** Fine-tune `distilbert-base-cased` trên một bộ dữ liệu NER chuyên ngành (y tế, pháp lý, hoặc tài chính). So sánh với model nhỏ của spaCy. Ghi lại các bước kiểm tra rò rỉ dữ liệu (data leakage) và viết ra những gì khiến bạn bất ngờ.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Nghĩa thực sự là gì |
|------|-----------------|-----------------------|
| NER | Trích xuất tên | Gán nhãn các span token với type (PERSON, ORG, GPE, DATE, ...). |
| BIO | Lược đồ gán nhãn (tagging scheme) | `B-X` bắt đầu, `I-X` tiếp tục, `O` nằm ngoài. |
| BILOU | BIO cải tiến | Thêm `L-X` (last), `U-X` (unit) để ranh giới rõ ràng hơn. |
| CRF | Bộ phân loại có cấu trúc | Mô hình hóa sự chuyển tiếp giữa các nhãn, không chỉ riêng emission. Đảm bảo chuỗi hợp lệ. |
| Nested NER | Entity chồng lấn | Một span là một entity khác với sub-span của chính nó. BIO không thể biểu diễn điều này. |
| Entity-level F1 | Metric NER đúng chuẩn | Span dự đoán phải khớp chính xác với span thực. F1 ở mức token đánh giá cao hơn thực tế độ chính xác. |

## Đọc Thêm

- [Lample et al. (2016). Neural Architectures for Named Entity Recognition](https://arxiv.org/abs/1603.01360), bài báo về BiLSTM-CRF. Kinh điển.
- [Devlin et al. (2018). BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805), giới thiệu pattern token-classification đã trở thành chuẩn.
- [spaCy linguistic features, named entities](https://spacy.io/usage/linguistic-features#named-entities), tài liệu tham khảo thực tế cho mọi thuộc tính trên `Doc.ents` và `Span`.
- [seqeval](https://github.com/chakki-works/seqeval), thư viện metric chính xác. Luôn dùng nó.
