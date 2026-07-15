# Subword Tokenization — BPE, WordPiece, Unigram, SentencePiece

> Word tokenizer bó tay trước từ chưa từng gặp. Character tokenizer thì làm chuỗi dài phình ra không kiểm soát. Subword tokenizer dung hòa cả hai. Mọi LLM hiện đại đều dùng một trong số này.

**Loại:** Học
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 5 · 01 (Text Processing), Phase 5 · 04 (GloVe / FastText / Subword)
**Thời gian:** ~60 phút

## Vấn Đề

Vocabulary của bạn có 50.000 từ. Một người dùng gõ "untokenizable". Tokenizer trả về `[UNK]`. Mô hình lúc này không còn tín hiệu gì về từ đó nữa. Tệ hơn: tài liệu ở percentile thứ 90 trong corpus của bạn có tới 40 từ hiếm, tức là 40 bit thông tin bị mất mỗi tài liệu.

Subword tokenization giải quyết vấn đề này. Từ phổ biến vẫn là một token duy nhất. Từ hiếm được phân rã thành các mảnh có ý nghĩa: `untokenizable` → `un`, `token`, `izable`. Dữ liệu huấn luyện bao phủ được mọi thứ vì suy cho cùng, chuỗi ký tự nào cũng là một dãy byte.

Mọi LLM tiên phong năm 2026 đều chạy trên một trong ba thuật toán (BPE, Unigram, WordPiece), được đóng gói trong một trong ba thư viện (tiktoken, SentencePiece, HF Tokenizers). Bạn không thể ship một language model mà không chọn một trong số này.

## Khái Niệm

![BPE vs Unigram vs WordPiece, character-by-character](../assets/subword-tokenization.svg)

**BPE (Byte-Pair Encoding).** Bắt đầu với vocabulary ở cấp độ ký tự. Đếm mọi cặp ký tự liền kề. Gộp (merge) cặp xuất hiện nhiều nhất thành một token mới. Lặp lại cho đến khi đạt kích thước vocabulary mục tiêu. Thuật toán thống trị: GPT-2/3/4, Llama, Gemma, Qwen2, Mistral.

**Byte-level BPE.** Cùng thuật toán nhưng áp dụng trên raw byte (256 token cơ sở) thay vì ký tự Unicode. Đảm bảo không bao giờ có token `[UNK]`, vì mọi chuỗi byte đều encode được. GPT-2 dùng 50.257 token (256 byte + 50.000 merge + 1 token đặc biệt).

**Unigram.** Bắt đầu với một vocabulary khổng lồ. Gán cho mỗi token một xác suất unigram. Lặp lại việc loại bỏ những token mà khi xóa đi ít làm giảm log-likelihood của corpus nhất. Có tính xác suất khi inference: có thể sample ra nhiều cách tokenize khác nhau (hữu ích cho data augmentation qua subword regularization). Được dùng bởi T5, mBART, ALBERT, XLNet, Gemma.

**WordPiece.** Gộp các cặp sao cho tối đa hóa likelihood của corpus huấn luyện, thay vì chỉ dựa trên tần suất thô. Được dùng bởi BERT, DistilBERT, ELECTRA.

**SentencePiece so với tiktoken.** SentencePiece là thư viện *huấn luyện* vocabulary (BPE hoặc Unigram) trực tiếp trên văn bản Unicode thô, mã hóa khoảng trắng thành `▁`. tiktoken là bộ *encoder* nhanh của OpenAI chạy trên các vocabulary đã dựng sẵn; nó không huấn luyện.

Quy tắc chọn nhanh:

- **Huấn luyện vocabulary mới:** SentencePiece (đa ngôn ngữ, không cần pre-tokenization) hoặc HF Tokenizers.
- **Inference nhanh trên GPT vocab:** tiktoken (cl100k_base, o200k_base).
- **Cả hai:** HF Tokenizers, một thư viện duy nhất vừa huấn luyện vừa serving.

```figure
bpe-merge
```

## Xây Dựng

### Bước 1: BPE từ đầu

Xem `code/main.py`. Vòng lặp chính:

```python
def train_bpe(corpus, num_merges):
    vocab = {tuple(word) + ("</w>",): count for word, count in corpus.items()}
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for symbols, freq in vocab.items():
            for a, b in zip(symbols, symbols[1:]):
                pairs[(a, b)] += freq
        if not pairs:
            break
        best = pairs.most_common(1)[0][0]
        merges.append(best)
        vocab = apply_merge(vocab, best)
    return merges
```

Có ba điều quan trọng thuật toán này thể hiện. `</w>` đánh dấu kết thúc từ để "low" (suffix) và "lower" (prefix) không bị nhầm lẫn. Trọng số theo tần suất khiến các cặp xuất hiện nhiều thắng trước. Danh sách merge có thứ tự, và lúc inference các merge được áp dụng đúng theo thứ tự huấn luyện.

### Bước 2: Encode bằng các merge đã học

```python
def encode_bpe(word, merges):
    symbols = list(word) + ["</w>"]
    for a, b in merges:
        i = 0
        while i < len(symbols) - 1:
            if symbols[i] == a and symbols[i + 1] == b:
                symbols = symbols[:i] + [a + b] + symbols[i + 2:]
            else:
                i += 1
    return symbols
```

Đây là cách cài đặt naive với độ phức tạp O(n·|merges|). Các implementation production (tiktoken, HF Tokenizers) dùng tra cứu merge-rank kết hợp priority queue, chạy gần như tuyến tính.

### Bước 3: SentencePiece trong thực tế

```python
import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="corpus.txt",
    model_prefix="my_tokenizer",
    vocab_size=8000,
    model_type="bpe",          # or "unigram"
    character_coverage=0.9995, # lower for CJK (e.g. 0.9995 for English, 0.995 for Japanese)
    normalization_rule_name="nmt_nfkc",
)

sp = spm.SentencePieceProcessor(model_file="my_tokenizer.model")
print(sp.encode("untokenizable", out_type=str))
# ['▁un', 'token', 'izable']
```

Lưu ý: không cần pre-tokenization, khoảng trắng được mã hóa thành `▁`, tham số `character_coverage` quyết định mức độ "cứng rắn" khi giữ lại ký tự hiếm hay ánh xạ chúng sang `<unk>`.

### Bước 4: tiktoken cho các vocab tương thích OpenAI

```python
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
print(enc.encode("untokenizable"))        # [127340, 101028]
print(len(enc.encode("Hello, world!")))   # 4
```

Chỉ dùng để encode. Nhanh (backend viết bằng Rust). Khớp chính xác với cách GPT-4/5 tokenize, phục vụ đếm byte, ước tính chi phí, và tính toán ngân sách context-window.

## Những Cạm Bẫy Vẫn Còn Tồn Tại Năm 2026

- **Tokenizer drift.** Huấn luyện trên vocab A nhưng deploy lại dùng vocab B. Token ID lệch nhau, mô hình trả ra output vô nghĩa. Kiểm tra hash của `tokenizer.json` trong CI.
- **Sự mơ hồ của khoảng trắng.** BPE tạo ra token khác nhau cho "hello" và " hello". Luôn khai báo rõ ràng `add_special_tokens` và `add_prefix_space`.
- **Undertraining đa ngôn ngữ.** Corpus nghiêng nặng về tiếng Anh tạo ra vocabulary khiến các script không phải Latin bị chẻ nhỏ ra thành nhiều hơn 5-10 lần số token. Cùng một prompt tốn chi phí gấp 5-10 lần khi dùng tiếng Nhật/Ả Rập trên GPT-3.5. o200k_base đã khắc phục một phần vấn đề này.
- **Emoji bị chẻ nhỏ.** Một emoji đơn lẻ có thể chiếm tới 5 token. Cần kiểm tra kỹ cách xử lý emoji khi tính ngân sách context.

## Áp Dụng

Bộ công cụ năm 2026:

| Tình huống | Lựa chọn |
|-----------|------|
| Huấn luyện mô hình đơn ngôn ngữ từ đầu | HF Tokenizers (BPE) |
| Huấn luyện mô hình đa ngôn ngữ | SentencePiece (Unigram, `character_coverage=0.9995`) |
| Phục vụ API tương thích OpenAI | tiktoken (`o200k_base` cho GPT-4+) |
| Vocab đặc thù theo domain (code, toán, protein) | Huấn luyện BPE riêng trên corpus domain, sau đó merge với vocab gốc |
| Inference trên thiết bị biên, mô hình nhỏ | Unigram (vocabulary nhỏ hơn hoạt động tốt hơn) |

Kích thước vocabulary là một quyết định về scaling, không phải một hằng số cố định. Quy tắc ước lượng nhanh: 32k cho mô hình <1B tham số, 50-100k cho 1-10B, 200k+ cho các mô hình đa ngôn ngữ/tiên phong.

## Đưa Vào Thực Chiến

Lưu thành `outputs/skill-bpe-vs-wordpiece.md`:

```markdown
---
name: tokenizer-picker
description: Pick tokenizer algorithm, vocab size, library for a given corpus and deployment target.
version: 1.0.0
phase: 5
lesson: 19
tags: [nlp, tokenization]
---

Given a corpus (size, languages, domain) and deployment target (training from scratch / fine-tuning / API-compatible inference), output:

1. Algorithm. BPE, Unigram, or WordPiece. One-sentence reason.
2. Library. SentencePiece, HF Tokenizers, or tiktoken. Reason.
3. Vocab size. Rounded to nearest 1k. Reason tied to model size and language coverage.
4. Coverage settings. `character_coverage`, `byte_fallback`, special-token list.
5. Validation plan. Average tokens-per-word on held-out set, OOV rate, compression ratio, round-trip decode equality.

Refuse to train a character-coverage <0.995 tokenizer on corpora with rare-script content. Refuse to ship a vocab without a frozen `tokenizer.json` hash check in CI. Flag any monolingual tokenizer under 16k vocab as likely under-spec.
```

## Bài Tập

1. **Dễ.** Huấn luyện một BPE với 500 merge trên corpus nhỏ trong `code/main.py`. Encode ba từ giữ lại (held-out). Bao nhiêu từ trong số đó ra đúng 1 token, bao nhiêu ra >1 token?
2. **Trung bình.** So sánh số lượng token trên 100 câu tiếng Anh từ Wikipedia giữa `cl100k_base`, `o200k_base`, và một SentencePiece BPE bạn tự huấn luyện với vocab=32k. Báo cáo tỷ lệ nén (compression ratio) của từng cái.
3. **Khó.** Huấn luyện cùng một corpus với BPE, Unigram, và WordPiece. Đo độ chính xác downstream khi dùng từng loại cho một bộ phân loại cảm xúc (sentiment classifier) nhỏ. Sự khác biệt về lựa chọn thuật toán có làm thay đổi kết quả quá 1 điểm F1 không?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| BPE | Byte-Pair Encoding | Gộp tham lam (greedy) các cặp ký tự xuất hiện nhiều nhất cho đến khi đạt kích thước vocab mục tiêu. |
| Byte-level BPE | Không bao giờ có token unknown | BPE trên 256 byte thô; GPT-2 / Llama dùng cách này. |
| Unigram | Tokenizer mang tính xác suất | Cắt tỉa từ một tập ứng viên lớn dựa trên log-likelihood; được T5, Gemma sử dụng. |
| SentencePiece | "Cái xử lý khoảng trắng" | Thư viện huấn luyện BPE/Unigram trên văn bản thô; khoảng trắng được mã hóa thành `▁`. |
| tiktoken | "Cái nhanh" | Bộ encoder BPE của OpenAI viết bằng Rust, chạy trên các vocab dựng sẵn. Không huấn luyện. |
| Merge list | "Dãy số ma thuật" | Danh sách có thứ tự các merge `(a, b) → ab`; lúc inference áp dụng đúng theo thứ tự đó. |
| Character coverage | Hiếm đến mức nào thì bị loại? | Tỷ lệ ký tự trong corpus huấn luyện mà tokenizer phải bao phủ; giá trị điển hình khoảng 0.9995. |

## Đọc Thêm

- [Sennrich, Haddow, Birch (2015). Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909), bài báo gốc về BPE.
- [Kudo (2018). Subword Regularization with Unigram Language Model](https://arxiv.org/abs/1804.10959), bài báo gốc về Unigram.
- [Kudo, Richardson (2018). SentencePiece: A simple and language independent subword tokenizer](https://arxiv.org/abs/1808.06226), bài báo về thư viện SentencePiece.
- [Hugging Face — Summary of the tokenizers](https://huggingface.co/docs/transformers/tokenizer_summary), tài liệu tham khảo súc tích.
- [OpenAI tiktoken repo](https://github.com/openai/tiktoken), cookbook và danh sách encoding.
