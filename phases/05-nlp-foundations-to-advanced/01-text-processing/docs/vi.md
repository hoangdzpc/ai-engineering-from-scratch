# Text Processing, Tokenization, Stemming, Lemmatization

> Ngôn ngữ vốn liên tục (continuous). Model chỉ hiểu rời rạc (discrete). Preprocessing chính là cây cầu nối giữa hai thế giới đó.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 2 · 14 (Naive Bayes)
**Thời lượng:** ~45 phút

## Vấn Đề

Model không thể đọc trực tiếp câu "The cats were running." Nó chỉ đọc được các số nguyên.

Mọi hệ thống NLP đều bắt đầu bằng ba câu hỏi giống nhau. Một từ bắt đầu và kết thúc ở đâu. Gốc (root) của từ là gì. Làm sao để coi "run", "running", "ran" là cùng một thứ khi điều đó có ích, và là những thứ khác nhau khi không.

Làm sai tokenization thì model sẽ học từ dữ liệu rác. Nếu tokenizer của bạn coi `don't` là một token nhưng lại tách `do n't` thành hai token, phân phối dữ liệu huấn luyện (training distribution) sẽ bị chia đôi. Nếu stemmer gộp `organization` và `organ` về cùng một stem, topic modeling sẽ hỏng hoàn toàn. Nếu lemmatizer cần thông tin part-of-speech (POS) làm ngữ cảnh nhưng bạn không truyền vào, động từ sẽ bị xử lý như danh từ.

Bài học này xây dựng ba bước preprocessing từ đầu, sau đó cho thấy NLTK và spaCy làm công việc tương tự như thế nào để bạn thấy được sự đánh đổi (tradeoff) giữa các lựa chọn.

## Khái Niệm

Ba phép biến đổi. Mỗi phép có một nhiệm vụ và một kiểu thất bại (failure mode) riêng.

**Tokenization** tách một chuỗi thành các token. Từ "token" được dùng mơ hồ một cách có chủ đích, vì độ chi tiết (granularity) phù hợp phụ thuộc vào tác vụ. Word-level cho NLP cổ điển. Subword cho transformer. Character cho các ngôn ngữ không có khoảng trắng.

**Stemming** chặt bỏ hậu tố (suffix) theo các quy tắc cứng. Nhanh, thô bạo, và "ngu". `running -> run`. `organization -> organ`. Ví dụ thứ hai chính là kiểu thất bại điển hình.

**Lemmatization** đưa một từ về dạng gốc trong từ điển (dictionary form) bằng cách dùng kiến thức ngữ pháp. Chậm hơn, chính xác hơn, cần một bảng tra cứu (lookup table) hoặc bộ phân tích hình thái học (morphological analyzer). `ran -> run` (cần biết "ran" là thì quá khứ của "run"). `better -> good` (cần biết đây là dạng so sánh hơn).

Quy tắc chung. Dùng stemming khi tốc độ là ưu tiên và bạn chấp nhận được nhiễu (search indexing, phân loại thô). Dùng lemmatization khi ý nghĩa quan trọng (question answering, semantic search, bất cứ thứ gì người dùng sẽ đọc).

```figure
edit-distance
```

## Xây Dựng

### Bước 1: một regex word tokenizer

Tokenizer đơn giản và hữu ích nhất là tách chuỗi tại các ký tự không phải chữ/số (non-alphanumeric), đồng thời giữ dấu câu (punctuation) như các token riêng. Không hoàn hảo, không phải bản cuối cùng, nhưng chỉ cần một dòng code.

```python
import re

def tokenize(text):
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\sA-Za-z0-9]", text)
```

Ba pattern được xếp theo thứ tự ưu tiên. Từ có thể chứa dấu nháy đơn bên trong (`don't`, `it's`). Số thuần túy. Bất kỳ ký tự đơn lẻ nào không phải whitespace và không phải chữ/số được coi là một token độc lập (dấu câu).

```python
>>> tokenize("The cats weren't running at 3pm.")
['The', 'cats', "weren't", 'running', 'at', '3', 'pm', '.']
```

Các kiểu thất bại cần lưu ý. `3pm` bị tách thành `['3', 'pm']` vì chúng ta luân phiên giữa chuỗi chữ cái và chuỗi số. Đủ tốt cho phần lớn tác vụ. URL, email, hashtag đều sẽ bị vỡ. Với production, hãy thêm các pattern chuyên biệt trước các pattern tổng quát này.

### Bước 2: một Porter stemmer (chỉ step 1a)

Thuật toán Porter đầy đủ có năm giai đoạn (phase) quy tắc. Riêng step 1a đã bao phủ các hậu tố tiếng Anh phổ biến nhất và dạy được đúng khuôn mẫu (pattern) của thuật toán.

```python
def stem_step_1a(word):
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("ies"):
        return word[:-2]
    if word.endswith("ss"):
        return word
    if word.endswith("s") and len(word) > 1:
        return word[:-1]
    return word
```

```python
>>> [stem_step_1a(w) for w in ["caresses", "ponies", "caress", "cats"]]
['caress', 'poni', 'caress', 'cat']
```

Đọc các quy tắc theo thứ tự từ trên xuống. Quy tắc `ies -> i` là lý do vì sao `ponies -> poni`, chứ không phải `pony`. Porter thật có step 1b để sửa lỗi này. Các quy tắc cạnh tranh nhau. Quy tắc nào đứng trước sẽ thắng. Thứ tự quan trọng hơn bất kỳ quy tắc đơn lẻ nào.

### Bước 3: một lemmatizer dựa trên lookup table

Lemmatization đúng nghĩa cần đến hình thái học (morphology). Một phiên bản dễ tiếp cận cho mục đích giảng dạy là dùng một bảng lemma nhỏ kèm cơ chế fallback.

```python
LEMMA_TABLE = {
    ("running", "VERB"): "run",
    ("ran", "VERB"): "run",
    ("runs", "VERB"): "run",
    ("better", "ADJ"): "good",
    ("best", "ADJ"): "good",
    ("cats", "NOUN"): "cat",
    ("cat", "NOUN"): "cat",
    ("were", "VERB"): "be",
    ("was", "VERB"): "be",
    ("is", "VERB"): "be",
}

def lemmatize(word, pos):
    key = (word.lower(), pos)
    if key in LEMMA_TABLE:
        return LEMMA_TABLE[key]
    if pos == "VERB" and word.endswith("ing"):
        return word[:-3]
    if pos == "NOUN" and word.endswith("s"):
        return word[:-1]
    return word.lower()
```

```python
>>> lemmatize("running", "VERB")
'run'
>>> lemmatize("cats", "NOUN")
'cat'
>>> lemmatize("better", "ADJ")
'good'
>>> lemmatize("watched", "VERB")
'watched'
```

Trường hợp cuối cùng là điểm mấu chốt cần rút ra. `watched` không có trong bảng của chúng ta và cơ chế fallback chỉ xử lý được hậu tố `ing`. Lemmatization thật sự phải bao phủ `ed`, các động từ bất quy tắc, tính từ so sánh, số nhiều có biến đổi âm (`children -> child`). Đây chính là lý do các hệ thống production dùng WordNet, morphologizer của spaCy, hoặc một bộ phân tích hình thái học đầy đủ.

### Bước 4: ghép các bước lại thành pipeline

```python
def preprocess(text, pos_tagger=None):
    tokens = tokenize(text)
    stems = [stem_step_1a(t.lower()) for t in tokens]
    tags = pos_tagger(tokens) if pos_tagger else [(t, "NOUN") for t in tokens]
    lemmas = [lemmatize(word, pos) for word, pos in tags]
    return {"tokens": tokens, "stems": stems, "lemmas": lemmas}
```

Mảnh còn thiếu là một POS tagger. Phase 5 · 07 (POS Tagging) sẽ xây dựng nó. Còn bây giờ, mặc định mọi thứ là `NOUN` và chấp nhận giới hạn này.

## Sử Dụng

NLTK và spaCy cung cấp sẵn các phiên bản dùng cho production. Chỉ vài dòng code mỗi bên.

### NLTK

```python
import nltk
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("averaged_perceptron_tagger_eng")

from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag

text = "The cats were running."
tokens = word_tokenize(text)
stems = [PorterStemmer().stem(t) for t in tokens]
lemmatizer = WordNetLemmatizer()
tagged = pos_tag(tokens)


def nltk_pos_to_wordnet(tag):
    if tag.startswith("V"):
        return "v"
    if tag.startswith("J"):
        return "a"
    if tag.startswith("R"):
        return "r"
    return "n"


lemmas = [lemmatizer.lemmatize(t, nltk_pos_to_wordnet(tag)) for t, tag in tagged]
```

`word_tokenize` xử lý được contraction, Unicode, và các trường hợp biên (edge case) mà regex của chúng ta bỏ sót. `PorterStemmer` chạy đủ cả năm giai đoạn. `WordNetLemmatizer` cần POS tag được dịch từ hệ Penn Treebank của NLTK sang bộ ký hiệu viết tắt của WordNet. Đoạn code dịch này chính là phần mà hầu hết tutorial bỏ qua.

### spaCy

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("The cats were running.")

for token in doc:
    print(token.text, token.lemma_, token.pos_)
```

```
The      the     DET
cats     cat     NOUN
were     be      AUX
running  run     VERB
.        .       PUNCT
```

spaCy giấu toàn bộ pipeline phía sau lệnh `nlp(text)`. Tokenization, POS tagging, và lemmatization đều chạy cùng lúc. Nhanh hơn NLTK khi mở rộng quy mô (at scale). Chính xác hơn ngay từ đầu, không cần tinh chỉnh. Sự đánh đổi là bạn không thể dễ dàng thay thế từng thành phần riêng lẻ.

### Chọn cái nào cho tình huống nào

| Tình huống | Nên chọn |
|-----------|------|
| Giảng dạy, nghiên cứu, cần thay thế linh hoạt từng thành phần | NLTK |
| Production, đa ngôn ngữ, tốc độ là ưu tiên | spaCy |
| Pipeline transformer (bạn sẽ tokenize bằng tokenizer của chính model đó) | Dùng `tokenizers` / `transformers` và bỏ qua preprocessing cổ điển |

### Hai kiểu thất bại không ai cảnh báo trước

Hầu hết tutorial chỉ dạy thuật toán rồi dừng lại. Có hai thứ sẽ gây hại thật sự cho một pipeline preprocessing production, và gần như không ai nhắc đến.

**Trôi dạt khả năng tái lập (Reproducibility drift).** NLTK và spaCy thay đổi hành vi tokenization và lemmatizer giữa các phiên bản. Cái tạo ra `['do', "n't"]` ở spaCy 2.x có thể tạo ra `["don't"]` ở 3.x. Model của bạn được huấn luyện trên một phân phối dữ liệu. Lúc inference lại chạy trên một phân phối khác. Độ chính xác âm thầm suy giảm mà không ai biết tại sao. Hãy ghim (pin) phiên bản thư viện trong `requirements.txt`. Viết một bài test hồi quy (regression test) cho preprocessing để đóng băng kết quả tokenization mong đợi của 20 câu mẫu. Chạy test này ở mỗi lần nâng cấp.

**Lệch pha giữa training và inference (Training / inference mismatch).** Huấn luyện với preprocessing mạnh tay (viết thường, loại bỏ stopword, stemming), rồi deploy trên input thô của người dùng, và chứng kiến hiệu năng sụp đổ. Đây là lỗi production NLP phổ biến nhất. Nếu bạn preprocessing lúc training, bạn buộc phải chạy đúng y hệt hàm đó lúc inference. Hãy đóng gói preprocessing thành một function nằm trong package của model, không phải một cell notebook mà team serving sẽ viết lại theo ý riêng.

## Triển Khai

Một prompt tái sử dụng được, giúp kỹ sư chọn chiến lược preprocessing mà không cần đọc ba cuốn sách giáo khoa.

Lưu vào `outputs/prompt-preprocessing-advisor.md`:

```markdown
---
name: preprocessing-advisor
description: Recommends a tokenization, stemming, and lemmatization setup for an NLP task.
phase: 5
lesson: 01
---

You advise on classical NLP preprocessing. Given a task description, you output:

1. Tokenization choice (regex, NLTK word_tokenize, spaCy, or transformer tokenizer). Explain why.
2. Whether to stem, lemmatize, both, or neither. Explain why.
3. Specific library calls. Name the functions. Quote the POS-tag translation if NLTK is involved.
4. One failure mode the user should test for.

Refuse to recommend stemming for user-visible text. Refuse to recommend lemmatization without POS tags. Flag non-English input as needing a different pipeline.
```

## Bài Tập

1. **Dễ.** Mở rộng `tokenize` để giữ URL thành một token duy nhất. Test: `tokenize("Visit https://example.com today.")` phải tạo ra một token URL duy nhất.
2. **Trung bình.** Cài đặt Porter step 1b. Nếu một từ chứa nguyên âm và kết thúc bằng `ed` hoặc `ing`, loại bỏ nó. Xử lý quy tắc phụ âm đôi (`hopping -> hop`, không phải `hopp`).
3. **Khó.** Xây dựng một lemmatizer dùng WordNet làm bảng tra cứu, nhưng fallback về Porter stemmer của bạn khi WordNet không có entry tương ứng. Đo độ chính xác trên một corpus đã gắn tag, so sánh với WordNet thuần và Porter thuần.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Token | Một từ | Bất kỳ đơn vị nào mà model tiêu thụ. Có thể là word, subword, character, hoặc byte. |
| Stem | Gốc của từ | Kết quả của việc chặt hậu tố theo quy tắc. Không phải lúc nào cũng là một từ có thật. |
| Lemma | Dạng từ điển | Dạng bạn sẽ tra trong từ điển. Cần ngữ cảnh ngữ pháp để tính đúng. |
| POS tag | Từ loại | Nhóm như NOUN, VERB, ADJ. Cần thiết để lemmatize chính xác. |
| Morphology | Quy tắc hình dạng của từ | Cách một từ biến đổi hình thái theo thì, số, cách (case). Lemmatization phụ thuộc vào nó. |

## Đọc Thêm

- [Porter, M. F. (1980). An algorithm for suffix stripping](https://tartarus.org/martin/PorterStemmer/def.txt), bài báo gốc, năm trang, vẫn là lời giải thích rõ ràng nhất.
- [spaCy 101, linguistic features](https://spacy.io/usage/linguistic-features), cách một pipeline thật sự được kết nối.
- [NLTK book, chapter 3](https://www.nltk.org/book/ch03.html), các trường hợp biên trong tokenization mà bạn chưa từng nghĩ tới.
