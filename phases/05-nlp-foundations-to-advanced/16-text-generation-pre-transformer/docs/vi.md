# Sinh Văn Bản Trước Kỷ Nguyên Transformer - Mô Hình Ngôn Ngữ N-gram

> Nếu một từ khiến ta bất ngờ, mô hình đó tệ. Perplexity biến sự bất ngờ đó thành một con số. Smoothing giữ cho con số đó luôn hữu hạn.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 5 · 01 (Text Processing), Phase 2 · 14 (Naive Bayes)
**Thời gian:** ~45 phút

## Vấn đề

Trước khi có transformer, trước khi có RNN, trước khi có word embeddings, một language model dự đoán từ tiếp theo bằng cách đếm xem nó đã theo sau `n-1` từ trước đó bao nhiêu lần. Đếm "the cat" → "sat" 47 lần, "the cat" → "jumped" 12 lần, "the cat" → "refrigerator" 0 lần. Chuẩn hóa (normalize) để có được một phân phối xác suất.

Đó chính là n-gram language model. Nó đã vận hành mọi speech recognizer, mọi spell checker, và mọi hệ thống phrase-based machine translation từ năm 1980 đến 2015. Nó vẫn còn được dùng khi bạn cần language modeling giá rẻ, chạy trực tiếp trên thiết bị (on-device).

Vấn đề thú vị nằm ở chỗ phải xử lý thế nào với những n-gram chưa từng thấy. Một mô hình dựa thuần túy vào count sẽ gán xác suất 0 cho bất cứ thứ gì nó chưa từng gặp, điều này là thảm họa vì các câu thường dài và hầu như câu dài nào cũng chứa ít nhất một sequence chưa từng thấy. Năm mươi năm nghiên cứu về smoothing đã giải quyết vấn đề đó. Kneser-Ney smoothing chính là kết quả, và deep learning hiện đại đã kế thừa truyền thống thực nghiệm này.

## Khái niệm

![N-gram model: count, smooth, generate](../assets/ngram.svg)

**Xác suất N-gram:** `P(w_i | w_{i-n+1}, ..., w_{i-1})`. Cố định `n` (thường là 3 cho trigram, 4 cho 4-gram). Tính từ count:

```text
P(w | context) = count(context, w) / count(context)
```

**Vấn đề zero-count.** Bất kỳ n-gram nào không xuất hiện lúc training đều nhận xác suất 0. Một nghiên cứu năm 2007 trên Brown corpus cho thấy ngay cả một mô hình 4-gram cũng có tới 30% các 4-gram trong tập held-out chưa từng xuất hiện lúc training. Bạn không thể evaluate trên bất kỳ văn bản thực tế nào nếu không có smoothing.

**Các cách tiếp cận smoothing, xếp theo mức độ tinh vi tăng dần:**

1. **Laplace (add-one).** Cộng 1 vào mọi count. Đơn giản, nhưng tệ với các sự kiện hiếm.
2. **Good-Turing.** Phân bổ lại probability mass từ các sự kiện tần suất cao sang các sự kiện chưa từng thấy, dựa trên frequency-of-frequencies.
3. **Interpolation.** Kết hợp các ước lượng n-gram, (n-1)-gram, v.v. với các trọng số có thể điều chỉnh (tunable weights).
4. **Backoff.** Nếu n-gram có count bằng 0, lùi về (n-1)-gram. Katz backoff chuẩn hóa cách làm này.
5. **Absolute discounting.** Trừ đi một discount cố định `D` khỏi mọi count, rồi phân phối lại cho các sự kiện chưa từng thấy.
6. **Kneser-Ney.** Absolute discounting cộng với một lựa chọn thông minh cho mô hình bậc thấp hơn: dùng *continuation probability* (một từ xuất hiện trong bao nhiêu context khác nhau) thay vì tần suất thô.

Cái nhìn sâu sắc của Kneser-Ney nằm ở đây. "San Francisco" là một bigram phổ biến. Unigram "Francisco" hầu như chỉ xuất hiện sau "San." Absolute discounting kiểu naive sẽ gán cho "Francisco" một xác suất unigram cao (vì count của nó cao). Kneser-Ney nhận ra rằng "Francisco" chỉ xuất hiện trong đúng một context và hạ continuation probability của nó xuống tương ứng. Kết quả: một bigram mới lạ kết thúc bằng "Francisco" sẽ nhận được xác suất thấp một cách hợp lý.

**Evaluation: perplexity.** Là lũy thừa (exponent) của trung bình negative log-likelihood trên mỗi từ, tính trên một tập test held-out. Càng thấp càng tốt. Perplexity bằng 100 nghĩa là mô hình đang "bối rối" tương đương với việc chọn ngẫu nhiên đều giữa 100 từ.

```text
perplexity = exp(- (1/N) * Σ log P(w_i | context_i))
```

```figure
ngram-backoff
```

## Xây dựng

### Bước 1: đếm trigram

```python
from collections import Counter, defaultdict


def train_ngram(corpus_tokens, n=3):
    ngrams = Counter()
    contexts = Counter()
    for sentence in corpus_tokens:
        padded = ["<s>"] * (n - 1) + sentence + ["</s>"]
        for i in range(len(padded) - n + 1):
            ctx = tuple(padded[i:i + n - 1])
            word = padded[i + n - 1]
            ngrams[ctx + (word,)] += 1
            contexts[ctx] += 1
    return ngrams, contexts


def raw_probability(ngrams, contexts, context, word):
    ctx = tuple(context)
    if contexts.get(ctx, 0) == 0:
        return 0.0
    return ngrams.get(ctx + (word,), 0) / contexts[ctx]
```

Input là một list các câu đã được tokenize. Output là các n-gram count và context count. `<s>` và `</s>` là ranh giới câu (sentence boundaries).

### Bước 2: Laplace smoothing

```python
def laplace_probability(ngrams, contexts, vocab_size, context, word):
    ctx = tuple(context)
    numerator = ngrams.get(ctx + (word,), 0) + 1
    denominator = contexts.get(ctx, 0) + vocab_size
    return numerator / denominator
```

Cộng 1 vào mọi count. Có tác dụng smoothing nhưng lại phân bổ quá nhiều mass cho các sự kiện chưa từng thấy, gây hại luôn cả những sự kiện hiếm nhưng đã biết.

### Bước 3: Kneser-Ney (bigram, interpolated)

```python
def kneser_ney_bigram_model(corpus_tokens, discount=0.75):
    unigrams = Counter()
    bigrams = Counter()
    unigram_contexts = defaultdict(set)

    for sentence in corpus_tokens:
        padded = ["<s>"] + sentence + ["</s>"]
        for i, w in enumerate(padded):
            unigrams[w] += 1
            if i > 0:
                prev = padded[i - 1]
                bigrams[(prev, w)] += 1
                unigram_contexts[w].add(prev)

    total_unique_bigrams = sum(len(ctx_set) for ctx_set in unigram_contexts.values())
    continuation_prob = {
        w: len(ctx_set) / total_unique_bigrams for w, ctx_set in unigram_contexts.items()
    }

    context_totals = Counter()
    for (prev, w), count in bigrams.items():
        context_totals[prev] += count

    unique_follow = defaultdict(set)
    for (prev, w) in bigrams:
        unique_follow[prev].add(w)

    def prob(prev, w):
        count = bigrams.get((prev, w), 0)
        denom = context_totals.get(prev, 0)
        if denom == 0:
            return continuation_prob.get(w, 1e-9)
        first_term = max(count - discount, 0) / denom
        lambda_prev = discount * len(unique_follow[prev]) / denom
        return first_term + lambda_prev * continuation_prob.get(w, 1e-9)

    return prob
```

Có ba phần chuyển động chính. `continuation_prob` nắm bắt câu hỏi "từ này xuất hiện trong bao nhiêu context khác nhau?" (đây chính là điểm cải tiến của Kneser-Ney). `lambda_prev` là phần mass được giải phóng nhờ discount, dùng làm trọng số cho backoff. Xác suất cuối cùng là tổng của phần chính đã bị discount cộng với phần continuation đã có trọng số.

### Bước 4: sinh văn bản bằng sampling

```python
import random


def generate(prob_fn, vocab, prefix, max_len=30, seed=0):
    rng = random.Random(seed)
    tokens = list(prefix)
    for _ in range(max_len):
        candidates = [(w, prob_fn(tokens[-1], w)) for w in vocab]
        total = sum(p for _, p in candidates)
        r = rng.random() * total
        acc = 0.0
        for w, p in candidates:
            acc += p
            if r <= acc:
                tokens.append(w)
                break
        if tokens[-1] == "</s>":
            break
    return tokens
```

Sampling tỷ lệ thuận với xác suất. Luôn cho ra output khác nhau tùy theo seed. Để có output kiểu beam-search, hãy chọn argmax ở mỗi bước (greedy) và thêm vào một chút yếu tố ngẫu nhiên (temperature).

### Bước 5: perplexity

```python
import math


def perplexity(prob_fn, sentences):
    total_log_prob = 0.0
    total_tokens = 0
    for sentence in sentences:
        padded = ["<s>"] + sentence + ["</s>"]
        for i in range(1, len(padded)):
            p = prob_fn(padded[i - 1], padded[i])
            total_log_prob += math.log(max(p, 1e-12))
            total_tokens += 1
    return math.exp(-total_log_prob / total_tokens)
```

Càng thấp càng tốt. Với Brown corpus, một mô hình 4-gram KN được tinh chỉnh tốt đạt perplexity khoảng 140. Một transformer LM đạt 15-30 trên cùng tập test đó. Khoảng cách này khoảng gấp 10 lần. Chính khoảng cách đó là lý do cả lĩnh vực đã chuyển hướng.

## Sử dụng

- **Giảng dạy NLP cổ điển.** Cách rõ ràng nhất để tiếp cận smoothing, MLE, và perplexity mà bạn có thể có được.
- **KenLM.** Thư viện n-gram dùng trong production. Được dùng làm rescorer trong các hệ thống speech và MT, nơi độ trễ thấp là điều quan trọng.
- **Autocomplete trên thiết bị (on-device).** Các mô hình trigram trong bàn phím. Vẫn còn được dùng.
- **Baseline.** Luôn tính perplexity của n-gram LM trước khi tuyên bố neural LM của bạn tốt. Nếu transformer của bạn không vượt qua KN với khoảng cách rõ rệt, có gì đó không ổn.

## Triển khai

Lưu thành `outputs/prompt-lm-baseline.md`:

```markdown
---
name: lm-baseline
description: Build a reproducible n-gram language model baseline before training a neural LM.
phase: 5
lesson: 16
---

Given a corpus and target use (next-word prediction, rescoring, perplexity baseline), output:

1. N-gram order. Trigram for general English, 4-gram if corpus is large, 5-gram for speech rescoring.
2. Smoothing. Modified Kneser-Ney is the default; Laplace only for teaching.
3. Library. `kenlm` for production, `nltk.lm` for teaching, roll your own only to learn.
4. Evaluation. Held-out perplexity with consistent tokenization between train and test sets.

Refuse to report perplexity computed with different tokenization between systems being compared, perplexity numbers are comparable only under identical tokenization. Flag OOV rate in test set; KN handles OOV poorly unless you reserve a special <UNK> token during training.
```

## Bài tập

1. **Dễ.** Train một trigram LM trên corpus Shakespeare gồm 1,000 câu. Sinh ra 20 câu. Chúng sẽ hợp lý ở cấp độ cục bộ (locally plausible) nhưng thiếu mạch lạc ở cấp độ toàn cục (globally incoherent). Đây là demo kinh điển.
2. **Trung bình.** Cài đặt perplexity cho mô hình KN của bạn trên một tập held-out Shakespeare. So sánh với Laplace. Bạn sẽ thấy KN cho perplexity thấp hơn 30-50%.
3. **Khó.** Xây dựng một trigram spell corrector: với một từ bị viết sai chính tả và context của nó, sinh ra các phương án sửa và xếp hạng theo context probability dưới LM. Evaluate trên Birkbeck spelling corpus (public).

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| N-gram | Chuỗi từ | Một sequence gồm `n` token liên tiếp. |
| Smoothing | Tránh xác suất bằng 0 | Phân bổ lại probability mass để các sự kiện chưa từng thấy có xác suất khác 0. |
| Perplexity | Metric đo chất lượng LM | `exp(-average log-prob)` trên held-out data. Càng thấp càng tốt. |
| Backoff | Lùi về context ngắn hơn | Nếu count của trigram bằng 0, dùng bigram. Katz backoff chuẩn hóa cách làm này. |
| Kneser-Ney | Smoothing tốt nhất cho n-gram | Absolute discounting + continuation probability cho mô hình bậc thấp hơn. |
| Continuation probability | Đặc thù của KN | `P(w)` được weight theo số lượng context mà `w` xuất hiện, thay vì theo count thô. |

## Đọc thêm

- [Jurafsky and Martin, Speech and Language Processing, Chapter 3 (2026 draft)](https://web.stanford.edu/~jurafsky/slp3/3.pdf), cách trình bày kinh điển về n-gram LM và smoothing.
- [Chen and Goodman (1998). An Empirical Study of Smoothing Techniques for Language Modeling](https://dash.harvard.edu/handle/1/25104739), bài báo đã khẳng định Kneser-Ney là kỹ thuật smoothing n-gram tốt nhất.
- [Kneser and Ney (1995). Improved Backing-off for M-gram Language Modeling](https://ieeexplore.ieee.org/document/479394), bài báo gốc về KN.
- [KenLM](https://kheafield.com/code/kenlm/), n-gram LM dùng trong production, tốc độ nhanh, vẫn được dùng vào năm 2026 cho các ứng dụng nhạy cảm với độ trễ.
