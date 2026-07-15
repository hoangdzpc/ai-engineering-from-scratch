# GloVe, FastText, và Subword Embeddings

> Word2Vec huấn luyện một embedding cho mỗi từ. GloVe phân rã ma trận co-occurrence. FastText embed các mảnh nhỏ của từ. BPE bắc cầu sang transformer.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 5 · 03 (Word2Vec from Scratch)
**Time:** ~45 minutes

## The Problem

Word2Vec để lại hai câu hỏi còn bỏ ngỏ.

Thứ nhất, có một nhánh nghiên cứu song song phân rã trực tiếp ma trận co-occurrence (LSA, HAL) thay vì thực hiện cập nhật skip-gram theo kiểu online. Vậy cách tiếp cận lặp (iterative) của Word2Vec có thực sự tốt hơn về bản chất, hay sự khác biệt chỉ là hệ quả của cách hai phương pháp xử lý số đếm (counts)? **GloVe** trả lời câu hỏi đó: phân rã ma trận với một hàm loss được chọn cẩn thận cho kết quả ngang bằng hoặc tốt hơn Word2Vec, và chi phí huấn luyện lại thấp hơn.

Thứ hai, cả hai phương pháp đều không có cách xử lý những từ chưa từng gặp. `Zoomer-approved`, `dogecoin`, bất kỳ danh từ riêng nào mới xuất hiện tuần trước, hay mọi biến thể chia của một gốc từ hiếm. **FastText** khắc phục điều này bằng cách embed các character n-gram: một từ là tổng các thành phần của nó, bao gồm cả các hình vị (morpheme), nên ngay cả những từ ngoài từ vựng (out-of-vocabulary) cũng có được một vector hợp lý.

Thứ ba, khi transformer xuất hiện, câu hỏi lại dịch chuyển thêm một bước nữa. Từ vựng ở cấp độ từ (word-level) bị giới hạn ở khoảng một triệu mục; ngôn ngữ thực tế thì mở hơn nhiều so với con số đó. **Byte-pair encoding (BPE)** và các biến thể của nó giải quyết vấn đề này bằng cách học một bộ từ vựng gồm các đơn vị subword xuất hiện thường xuyên, đủ để bao phủ mọi thứ. Mọi tokenizer hiện đại của mọi LLM hiện đại đều là một subword tokenizer.

Bài học này sẽ đi qua cả ba phương pháp, sau đó giải thích khi nào nên dùng cái nào.

## The Concept

**GloVe (Global Vectors).** Xây dựng ma trận co-occurrence từ-từ `X`, trong đó `X[i][j]` là số lần từ `j` xuất hiện trong ngữ cảnh của từ `i`. Huấn luyện các vector sao cho `v_i · v_j + b_i + b_j ≈ log(X[i][j])`. Gán trọng số cho loss để các cặp từ xuất hiện quá thường xuyên không chi phối kết quả. Xong.

**FastText.** Một từ là tổng các character n-gram của nó cộng với chính từ đó. `where` trở thành `<wh, whe, her, ere, re>, <where>`. Vector của từ là tổng của các vector thành phần đó. Huấn luyện theo kiểu Word2Vec. Lợi ích: những từ chưa từng gặp (`whereupon`) vẫn được ghép ra từ các n-gram đã biết.

**BPE (Byte-Pair Encoding).** Bắt đầu với một bộ từ vựng gồm các byte (hoặc ký tự) riêng lẻ. Đếm mọi cặp liền kề trong corpus. Gộp (merge) cặp xuất hiện nhiều nhất thành một token mới. Lặp lại `k` lần. Kết quả: một bộ từ vựng gồm `k + 256` token, trong đó các chuỗi thường gặp (`ing`, `tion`, `the`) trở thành token đơn lẻ, còn các từ hiếm thì bị tách thành những mảnh quen thuộc. Mọi câu đều có thể được tokenize thành một thứ gì đó.

## Build It

### GloVe: factorize the co-occurrence matrix

```python
import numpy as np
from collections import Counter


def build_cooccurrence(docs, window=5):
    pair_counts = Counter()
    vocab = {}
    for doc in docs:
        for token in doc:
            if token not in vocab:
                vocab[token] = len(vocab)
    for doc in docs:
        indexed = [vocab[t] for t in doc]
        for i, center in enumerate(indexed):
            for j in range(max(0, i - window), min(len(indexed), i + window + 1)):
                if i != j:
                    distance = abs(i - j)
                    pair_counts[(center, indexed[j])] += 1.0 / distance
    return vocab, pair_counts


def glove_train(vocab, pair_counts, dim=16, epochs=100, lr=0.05, x_max=100, alpha=0.75, seed=0):
    n = len(vocab)
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.1, size=(n, dim))
    W_tilde = rng.normal(0, 0.1, size=(n, dim))
    b = np.zeros(n)
    b_tilde = np.zeros(n)

    for epoch in range(epochs):
        for (i, j), x_ij in pair_counts.items():
            weight = (x_ij / x_max) ** alpha if x_ij < x_max else 1.0
            diff = W[i] @ W_tilde[j] + b[i] + b_tilde[j] - np.log(x_ij)
            coef = weight * diff

            grad_W_i = coef * W_tilde[j]
            grad_W_tilde_j = coef * W[i]
            W[i] -= lr * grad_W_i
            W_tilde[j] -= lr * grad_W_tilde_j
            b[i] -= lr * coef
            b_tilde[j] -= lr * coef

    return W + W_tilde
```

Có hai chi tiết đáng chú ý. Hàm trọng số `f(x) = (x/x_max)^alpha` làm giảm trọng số của các cặp xuất hiện quá thường xuyên (như `(the, and)`) để chúng không lấn át loss. Embedding cuối cùng là tổng của bảng `W` (center) và `W_tilde` (context). Cộng cả hai bảng lại là một mẹo đã được công bố trong bài báo gốc, thường cho kết quả tốt hơn so với chỉ dùng một bảng.

### FastText: subword-aware embeddings

```python
def char_ngrams(word, n_min=3, n_max=6):
    wrapped = f"<{word}>"
    grams = {wrapped}
    for n in range(n_min, n_max + 1):
        for i in range(len(wrapped) - n + 1):
            grams.add(wrapped[i:i + n])
    return grams
```

```python
>>> char_ngrams("where")
{'<where>', '<wh', 'whe', 'her', 'ere', 're>', '<whe', 'wher', 'here', 'ere>', '<wher', 'where', 'here>'}
```

Mỗi từ được biểu diễn bằng tập hợp các n-gram của nó (thường dài từ 3 đến 6 ký tự). Embedding của từ là tổng các embedding của những n-gram đó. Để huấn luyện skip-gram, chỉ cần thay vào chỗ mà Word2Vec vốn dùng một vector đơn lẻ.

```python
def fasttext_vector(word, ngram_table):
    grams = char_ngrams(word)
    vecs = [ngram_table[g] for g in grams if g in ngram_table]
    if not vecs:
        return None
    return np.sum(vecs, axis=0)
```

Với một từ chưa từng gặp, bạn vẫn có được một vector miễn là một số n-gram của nó đã được biết đến. `whereupon` chia sẻ `<wh`, `her`, `ere`, và `<where` với `where`, nên hai từ này nằm gần nhau trong không gian vector.

### BPE: learned subword vocabulary

```python
def learn_bpe(corpus, k_merges):
    vocab = Counter()
    for word, freq in corpus.items():
        tokens = tuple(word) + ("</w>",)
        vocab[tokens] = freq

    merges = []
    for _ in range(k_merges):
        pair_freq = Counter()
        for tokens, freq in vocab.items():
            for a, b in zip(tokens, tokens[1:]):
                pair_freq[(a, b)] += freq
        if not pair_freq:
            break
        best = pair_freq.most_common(1)[0][0]
        merges.append(best)

        new_vocab = Counter()
        for tokens, freq in vocab.items():
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == best:
                    new_tokens.append(tokens[i] + tokens[i + 1])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            new_vocab[tuple(new_tokens)] = freq
        vocab = new_vocab
    return merges


def apply_bpe(word, merges):
    tokens = list(word) + ["</w>"]
    for a, b in merges:
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i + 1 < len(tokens) and tokens[i] == a and tokens[i + 1] == b:
                new_tokens.append(a + b)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        tokens = new_tokens
    return tokens
```

```python
>>> corpus = Counter({"low": 5, "lower": 2, "newest": 6, "widest": 3})
>>> merges = learn_bpe(corpus, k_merges=10)
>>> apply_bpe("lowest", merges)
['low', 'est</w>']
```

Ở vòng lặp đầu tiên, cặp liền kề xuất hiện nhiều nhất được gộp lại. Sau đủ số vòng lặp, các chuỗi con thường gặp (`low`, `est`, `tion`) trở thành token đơn lẻ, còn các từ hiếm thì bị tách ra một cách gọn gàng.

Các tokenizer thực tế của GPT / BERT / T5 học từ 30 nghìn đến 100 nghìn lượt merge. Kết quả: bất kỳ đoạn văn bản nào cũng được tokenize thành một chuỗi ID đã biết có độ dài giới hạn, không bao giờ có OOV.

## Use It

Trong thực tế, bạn hiếm khi tự huấn luyện bất kỳ phương pháp nào trong số này. Bạn sẽ load các checkpoint đã được huấn luyện sẵn (pre-trained).

```python
import fasttext.util
fasttext.util.download_model("en", if_exists="ignore")
ft = fasttext.load_model("cc.en.300.bin")
print(ft.get_word_vector("whereupon").shape)
print(ft.get_word_vector("zoomerapproved").shape)
```

Đối với subword tokenization kiểu BPE trong kỷ nguyên transformer:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
print(tok.tokenize("unbelievably tokenized"))
```

```
['un', 'bel', 'iev', 'ably', 'Ġtoken', 'ized']
```

Tiền tố `Ġ` đánh dấu ranh giới từ (một quy ước của GPT-2). Mọi tokenizer hiện đại đều là một biến thể của BPE, WordPiece (BERT), hoặc SentencePiece (T5, LLaMA).

### When to pick which

| Situation | Pick |
|-----------|------|
| Cần vector từ pre-trained dùng chung, không cần chịu được OOV | GloVe 300d |
| Cần vector từ pre-trained dùng chung, phải xử lý được lỗi chính tả / từ mới / ngôn ngữ giàu hình thái | FastText |
| Bất cứ thứ gì đưa vào transformer (huấn luyện hoặc inference) | Dùng đúng tokenizer đi kèm với model. Không bao giờ đổi. |
| Tự huấn luyện language model từ đầu | Huấn luyện một tokenizer BPE hoặc SentencePiece trên corpus của bạn trước |
| Phân loại văn bản (text classification) trong production với model tuyến tính | Vẫn là TF-IDF. Lesson 02. |

## Ship It

Lưu thành `outputs/skill-embeddings-picker.md`:

```markdown
---
name: tokenizer-picker
description: Pick a tokenization approach for a new language model or text pipeline.
version: 1.0.0
phase: 5
lesson: 04
tags: [nlp, tokenization, embeddings]
---

Given a task and dataset description, you output:

1. Tokenization strategy (word-level, BPE, WordPiece, SentencePiece, byte-level). One-sentence reason.
2. Vocabulary size target (e.g., 32k for an English-only LM, 64k-100k for multilingual).
3. Library call with the exact training command. Name the library. Quote the arguments.
4. One reproducibility pitfall. Tokenizer-model mismatch is the single most common silent production bug; call out which pair must be used together.

Refuse to recommend training a custom tokenizer when the user is fine-tuning a pretrained LLM. Refuse to recommend word-level tokenization for any model targeting production inference. Flag non-English / multi-script corpora as needing SentencePiece with byte fallback.
```

## Exercises

1. **Easy.** Chạy `char_ngrams("playing")` và `char_ngrams("played")`. Tính độ trùng lặp Jaccard (Jaccard overlap) giữa hai tập n-gram này. Bạn sẽ thấy phần chia sẻ đáng kể (`pla`, `lay`, `play`), đó là lý do vì sao FastText transfer tốt qua các biến thể hình thái (morphological variants).
2. **Medium.** Mở rộng `learn_bpe` để theo dõi sự tăng trưởng của bộ từ vựng. Vẽ biểu đồ số token trên mỗi ký tự corpus (tokens-per-corpus-character) theo số lượt merge. Bạn sẽ thấy mức nén giảm nhanh lúc đầu, rồi tiệm cận khoảng 2-3 ký tự trên mỗi token.
3. **Hard.** Huấn luyện một BPE với 1 nghìn lượt merge trên toàn bộ tác phẩm của Shakespeare. So sánh cách tokenize giữa các từ thông dụng và danh từ riêng hiếm gặp. Đo số token trung bình trên mỗi từ trước và sau khi huấn luyện. Viết lại những gì khiến bạn bất ngờ.

## Key Terms

| Term | What people say | What it actually means |
|------|-----------------|-----------------------|
| Co-occurrence matrix | Bảng tần suất từ-từ | `X[i][j]` = số lần từ `j` xuất hiện trong một cửa sổ (window) quanh từ `i`. |
| Subword | Một mảnh của từ | Một character n-gram (FastText) hoặc token đã học (BPE/WordPiece/SentencePiece). |
| BPE | Byte-pair encoding | Gộp lặp đi lặp lại các cặp liền kề xuất hiện thường xuyên nhất cho đến khi bộ từ vựng đạt kích thước mục tiêu. |
| OOV | Out of vocabulary (ngoài từ vựng) | Từ mà model chưa từng gặp. Word2Vec/GloVe thất bại. FastText và BPE xử lý được. |
| Byte-level BPE | BPE trên byte thô | Cơ chế của GPT-2. Bộ từ vựng bắt đầu với 256 byte, nên không bao giờ có OOV. |

## Further Reading

- [Pennington, Socher, Manning (2014). GloVe: Global Vectors for Word Representation](https://nlp.stanford.edu/pubs/glove.pdf) , bài báo GloVe, chỉ bảy trang, vẫn là bản trình bày (derivation) hay nhất về hàm loss này.
- [Bojanowski et al. (2017). Enriching Word Vectors with Subword Information](https://arxiv.org/abs/1607.04606) , FastText.
- [Sennrich, Haddow, Birch (2016). Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) , bài báo đã đưa BPE vào NLP hiện đại.
- [Hugging Face tokenizer summary](https://huggingface.co/docs/transformers/tokenizer_summary) , cách BPE, WordPiece, và SentencePiece thực sự khác nhau trong thực tế.
