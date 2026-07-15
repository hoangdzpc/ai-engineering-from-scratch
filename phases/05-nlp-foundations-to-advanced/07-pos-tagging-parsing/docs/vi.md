# POS Tagging và Syntactic Parsing

> Ngữ pháp từng lỗi thời một thời gian. Rồi mọi pipeline LLM đều cần validate structured extraction, và nó quay trở lại.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 5 · 01 (Text Processing), Phase 2 · 14 (Naive Bayes)
**Thời gian:** ~45 phút

## Vấn Đề

Lesson 01 đã hứa hẹn rằng lemmatization cần một part-of-speech tag. Nếu không biết `running` là động từ, một lemmatizer không thể rút gọn nó về `run`. Nếu không biết `better` là tính từ, nó không thể rút gọn về `good`.

Lời hứa đó ẩn giấu cả một subfield. Part-of-speech tagging gán các phạm trù ngữ pháp. Syntactic parsing khôi phục cấu trúc cây của câu: từ nào bổ nghĩa cho từ nào, động từ nào chi phối những argument nào. NLP cổ điển đã dành hai mươi năm để tinh chỉnh cả hai. Rồi deep learning gộp chúng lại thành một tác vụ token-classification trên nền một pretrained transformer, và cộng đồng nghiên cứu chuyển sang hướng khác.

Nhưng cộng đồng ứng dụng thì không. Mọi pipeline structured-extraction vẫn dùng POS và dependency tree ở bên dưới. JSON do LLM sinh ra được validate dựa trên các ràng buộc ngữ pháp. Các hệ thống question-answering phân rã query bằng dependency parse. Các công cụ đánh giá chất lượng machine translation kiểm tra sự tương ứng (alignment) của parse tree.

Đáng để biết. Lesson này giới thiệu các tagset, các baseline, và điểm mà bạn dừng việc tự implement từ đầu và chuyển sang gọi spaCy.

## Khái Niệm

**POS tagging** gán nhãn cho mỗi token với một phạm trù ngữ pháp. Tagset **Penn Treebank (PTB)** là mặc định cho tiếng Anh. 36 tag với những phân biệt mà người đọc bình thường thấy khá rườm rà: `NN` danh từ số ít, `NNS` danh từ số nhiều, `NNP` danh từ riêng số ít, `VBD` động từ thì quá khứ, `VBZ` động từ ngôi thứ 3 số ít thì hiện tại, v.v. Tagset **Universal Dependencies (UD)** thô hơn (17 tag) và không phụ thuộc ngôn ngữ; nó đã trở thành mặc định cho công việc cross-lingual.

```
The/DET cats/NOUN were/AUX running/VERB at/ADP 3pm/NOUN ./PUNCT
```

**Syntactic parsing** tạo ra một cây. Có hai trường phái chính:

- **Constituency parsing.** Noun phrase, verb phrase, prepositional phrase lồng vào nhau. Output là một cây các phạm trù non-terminal (NP, VP, PP) với các từ là lá.
- **Dependency parsing.** Mỗi từ có một head word duy nhất mà nó phụ thuộc vào, được gắn nhãn bằng một quan hệ ngữ pháp. Output là một cây trong đó mỗi cạnh là một bộ ba (head, dependent, relation).

Dependency parsing thắng thế vào thập niên 2010 vì nó tổng quát hóa gọn gàng qua các ngôn ngữ, đặc biệt là những ngôn ngữ có trật tự từ tự do.

```
running is ROOT
cats is nsubj of running
were is aux of running
at is prep of running
3pm is pobj of at
```

## Xây Dựng

### Bước 1: baseline most-frequent-tag

Bộ POS tagger ngây thơ nhất mà vẫn hoạt động. Với mỗi từ, dự đoán tag mà nó xuất hiện nhiều nhất trong tập train.

```python
from collections import Counter, defaultdict


def train_mft(train_examples):
    word_tag_counts = defaultdict(Counter)
    all_tags = Counter()
    for tokens, tags in train_examples:
        for token, tag in zip(tokens, tags):
            word_tag_counts[token.lower()][tag] += 1
            all_tags[tag] += 1
    word_best = {w: c.most_common(1)[0][0] for w, c in word_tag_counts.items()}
    default_tag = all_tags.most_common(1)[0][0]
    return word_best, default_tag


def predict_mft(tokens, word_best, default_tag):
    return [word_best.get(t.lower(), default_tag) for t in tokens]
```

Trên Brown corpus, baseline này đạt ~85% accuracy. Không tốt, nhưng đây là mức sàn mà không có model nghiêm túc nào nên rơi xuống dưới.

### Bước 2: bigram HMM tagger

Mô hình hóa xác suất đồng thời (joint probability) của chuỗi:

```
P(tags, words) = prod P(tag_i | tag_{i-1}) * P(word_i | tag_i)
```

Hai bảng: transition probabilities (tag cho trước tag trước đó), emission probabilities (từ cho trước tag). Ước lượng cả hai từ số đếm với Laplace smoothing. Decode bằng Viterbi (quy hoạch động trên tag lattice).

```python
import math


def train_hmm(train_examples, alpha=0.01):
    transitions = defaultdict(Counter)
    emissions = defaultdict(Counter)
    tags = set()
    vocab = set()

    for tokens, ts in train_examples:
        prev = "<BOS>"
        for token, tag in zip(tokens, ts):
            transitions[prev][tag] += 1
            emissions[tag][token.lower()] += 1
            tags.add(tag)
            vocab.add(token.lower())
            prev = tag
        transitions[prev]["<EOS>"] += 1

    return transitions, emissions, tags, vocab


def log_prob(table, given, key, smooth_denom, alpha):
    return math.log((table[given].get(key, 0) + alpha) / smooth_denom)


def viterbi(tokens, transitions, emissions, tags, vocab, alpha=0.01):
    tags_list = list(tags)
    n = len(tokens)
    V = [[0.0] * len(tags_list) for _ in range(n)]
    back = [[0] * len(tags_list) for _ in range(n)]

    for j, tag in enumerate(tags_list):
        em_denom = sum(emissions[tag].values()) + alpha * (len(vocab) + 1)
        tr_denom = sum(transitions["<BOS>"].values()) + alpha * (len(tags_list) + 1)
        tr = log_prob(transitions, "<BOS>", tag, tr_denom, alpha)
        em = log_prob(emissions, tag, tokens[0].lower(), em_denom, alpha)
        V[0][j] = tr + em
        back[0][j] = 0

    for i in range(1, n):
        for j, tag in enumerate(tags_list):
            em_denom = sum(emissions[tag].values()) + alpha * (len(vocab) + 1)
            em = log_prob(emissions, tag, tokens[i].lower(), em_denom, alpha)
            best_prev = 0
            best_score = -1e30
            for k, prev_tag in enumerate(tags_list):
                tr_denom = sum(transitions[prev_tag].values()) + alpha * (len(tags_list) + 1)
                tr = log_prob(transitions, prev_tag, tag, tr_denom, alpha)
                score = V[i - 1][k] + tr + em
                if score > best_score:
                    best_score = score
                    best_prev = k
            V[i][j] = best_score
            back[i][j] = best_prev

    last_best = max(range(len(tags_list)), key=lambda j: V[n - 1][j])
    path = [last_best]
    for i in range(n - 1, 0, -1):
        path.append(back[i][path[-1]])
    return [tags_list[j] for j in reversed(path)]
```

Bigram HMM trên Brown đạt ~93% accuracy. Bước nhảy từ 85% lên 93% chủ yếu đến từ transition probabilities, model học được rằng `DET NOUN` phổ biến còn `NOUN DET` thì hiếm.

### Bước 3: vì sao các tagger hiện đại vượt trội hơn

Transition và emission probabilities mang tính cục bộ (local). Chúng không thể nắm bắt được rằng `saw` là danh từ trong "I bought a saw" nhưng lại là động từ trong "I saw the movie." Một CRF với các feature tùy ý (suffix, word shape, từ trước và sau, bản thân từ) đạt ~97%. Một BiLSTM-CRF hoặc transformer đạt ~98%+.

Trần (ceiling) của tác vụ này được xác định bởi mức độ bất đồng giữa các annotator. Các annotator con người đồng ý với nhau khoảng 97% thời gian trên Penn Treebank. Các model vượt quá 98% có lẽ đang overfitting lên tập test.

### Bước 4: phác thảo dependency parsing

Việc tự implement dependency parsing hoàn chỉnh từ đầu nằm ngoài phạm vi bài này; phần trình bày kinh điển trong sách giáo khoa nằm ở Jurafsky và Martin. Có hai họ cổ điển cần biết:

- **Parser transition-based** (arc-eager, arc-standard) hoạt động như một shift-reduce parser: chúng đọc token, đẩy (shift) chúng lên stack, và áp dụng các hành động reduce để tạo ra các arc. Greedy decoding nhanh. Cài đặt kinh điển là MaltParser. Phiên bản neural hiện đại: transition-based parser của Chen và Manning.
- **Parser graph-based** (thuật toán Eisner, biaffine của Dozat-Manning) chấm điểm cho mọi cạnh head-dependent có thể có và chọn ra maximum spanning tree. Chậm hơn nhưng chính xác hơn.

Đối với phần lớn công việc ứng dụng, hãy gọi spaCy:

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("The cats were running at 3pm.")
for token in doc:
    print(f"{token.text:10s} tag={token.tag_:5s} pos={token.pos_:6s} dep={token.dep_:10s} head={token.head.text}")
```

```
The        tag=DT    pos=DET    dep=det        head=cats
cats       tag=NNS   pos=NOUN   dep=nsubj      head=running
were       tag=VBD   pos=AUX    dep=aux        head=running
running    tag=VBG   pos=VERB   dep=ROOT       head=running
at         tag=IN    pos=ADP    dep=prep       head=running
3pm        tag=NN    pos=NOUN   dep=pobj       head=at
.          tag=.     pos=PUNCT  dep=punct      head=running
```

Đọc cột `dep` từ dưới lên trên và cấu trúc ngữ pháp của câu sẽ hiện ra.

## Ứng Dụng

Mọi thư viện NLP production đều cung cấp POS và dependency parser như một phần của pipeline chuẩn.

- **spaCy** (`en_core_web_sm` / `md` / `lg` / `trf`). Nhanh, chính xác, tích hợp cùng tokenization + NER + lemmatization. `token.tag_` (Penn), `token.pos_` (UD), `token.dep_` (dependency relation).
- **Stanford NLP (stanza)**. Người kế nhiệm CoreNLP của Stanford. State-of-the-art trên hơn 60 ngôn ngữ.
- **trankit**. Dựa trên transformer, độ chính xác UD tốt.
- **NLTK**. `pos_tag`. Dùng được, chậm, cũ hơn. Phù hợp cho giảng dạy.

### Nơi điều này vẫn còn quan trọng năm 2026

- **Lemmatization.** Lesson 01 cần POS để lemmatize chính xác. Luôn luôn.
- **Structured extraction từ output của LLM.** Validate rằng một câu được sinh ra tuân thủ các ràng buộc ngữ pháp (ví dụ: sự hòa hợp chủ ngữ-động từ, các modifier bắt buộc).
- **Aspect-based sentiment.** Dependency parse cho bạn biết tính từ nào bổ nghĩa cho danh từ nào.
- **Query understanding.** "movies directed by Wes Anderson starring Bill Murray" được phân rã thành các ràng buộc có cấu trúc thông qua parse.
- **Cross-lingual transfer.** Tag UD và dependency relation không phụ thuộc ngôn ngữ, cho phép phân tích có cấu trúc zero-shot trên các ngôn ngữ mới.
- **Pipeline low-compute.** Nếu bạn không thể triển khai một transformer, POS + dependency parse + gazetteer sẽ giúp bạn đi được khá xa.

## Triển Khai

Lưu thành `outputs/skill-grammar-pipeline.md`:

```markdown
---
name: grammar-pipeline
description: Design a classical POS + dependency pipeline for a downstream NLP task.
version: 1.0.0
phase: 5
lesson: 07
tags: [nlp, pos, parsing]
---

Given a downstream task (information extraction, rewrite validation, query decomposition, lemmatization), you output:

1. Tagset to use. Penn Treebank for English-only legacy pipelines, Universal Dependencies for multilingual or cross-lingual.
2. Library. spaCy for most production, stanza for academic-grade multilingual, trankit for highest UD accuracy. Name the specific model ID.
3. Integration pattern. Show the 3-5 lines that call the library and consume the needed attributes (`.pos_`, `.dep_`, `.head`).
4. Failure mode to test. Noun-verb ambiguity (`saw`, `book`, `can`) and PP-attachment ambiguity are the classical traps. Sample 20 outputs and eyeball.

Refuse to recommend rolling your own parser. Building parsers from scratch is a research project, not an application task. Flag any pipeline that consumes POS tags without handling lowercase/uppercase variants as fragile.
```

## Bài Tập

1. **Dễ.** Sử dụng baseline most-frequent-tag trên một corpus đã gắn tag nhỏ (ví dụ: tập con Brown của NLTK), đo accuracy trên các câu held-out. Xác minh kết quả ~85%.
2. **Trung bình.** Huấn luyện bigram HMM ở trên và báo cáo precision/recall theo từng tag. HMM nhầm lẫn giữa những tag nào nhiều nhất?
3. **Khó.** Dùng dependency parse của spaCy để trích xuất các bộ ba subject-verb-object từ một mẫu 1000 câu. Đánh giá trên 50 bộ ba được gắn nhãn thủ công. Ghi lại nơi việc trích xuất thất bại (thường là câu bị động, các cấu trúc song song (coordination), và chủ ngữ bị lược bỏ).

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| POS tag | Loại của từ | Phạm trù ngữ pháp. PTB có 36 tag; UD có 17 tag. |
| Penn Treebank | Tagset chuẩn | Đặc thù cho tiếng Anh. Phân biệt chi tiết thì động từ và số của danh từ. |
| Universal Dependencies | Tagset đa ngôn ngữ | Thô hơn PTB; không phụ thuộc ngôn ngữ; mặc định cho công việc cross-lingual. |
| Dependency parse | Cây của câu | Mỗi từ có một head, mỗi cạnh có một quan hệ ngữ pháp. |
| Viterbi | Quy hoạch động | Tìm ra chuỗi tag có xác suất cao nhất dựa trên emissions và transitions. |

## Đọc Thêm

- [Jurafsky and Martin — Speech and Language Processing, chapters 8 and 18](https://web.stanford.edu/~jurafsky/slp3/) — cách trình bày kinh điển trong sách giáo khoa về POS và parsing.
- [Universal Dependencies project](https://universaldependencies.org/) — tagset và bộ sưu tập treebank cross-lingual được dùng bởi mọi parser đa ngôn ngữ.
- [spaCy linguistic features guide](https://spacy.io/usage/linguistic-features) — tài liệu tham khảo thực tiễn cho mọi attribute có trên `Token`.
- [Chen and Manning (2014). A Fast and Accurate Dependency Parser using Neural Networks](https://nlp.stanford.edu/pubs/emnlp2014-depparser.pdf) — bài báo đưa neural parser trở thành xu hướng chủ đạo.
