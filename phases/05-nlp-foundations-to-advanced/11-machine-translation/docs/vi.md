# Machine Translation

> Translation là bài toán đã nuôi sống nghiên cứu NLP suốt ba mươi năm, và vẫn đang tiếp tục nuôi sống nó cho đến bây giờ.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 5 · 10 (Attention Mechanism), Phase 5 · 04 (GloVe, FastText, Subword)
**Thời gian:** ~75 phút

## Vấn Đề

Một model đọc một câu ở ngôn ngữ này và tạo ra một câu ở ngôn ngữ khác. Độ dài thay đổi. Trật tự từ thay đổi. Một số từ nguồn ánh xạ sang nhiều từ đích, và ngược lại. Idiom (thành ngữ) từ chối mọi kiểu ánh xạ một đối một. "I miss you" trong tiếng Pháp là "tu me manques", nghĩa đen là "you are lacking to me" (bạn đang thiếu vắng đối với tôi). Không có kiểu alignment (căn chỉnh) cấp từ nào sống sót qua ví dụ đó.

Machine translation là bài toán đã buộc NLP phải phát minh ra encoder-decoder, attention, transformer, và cuối cùng là toàn bộ paradigm LLM. Mỗi bước tiến đều xuất hiện vì chất lượng translation là thứ đo lường được, và khoảng cách giữa con người và máy móc luôn bướng bỉnh không chịu thu hẹp.

Bài học này bỏ qua phần lịch sử và dạy thẳng pipeline đang hoạt động của năm 2026: encoder-decoder đa ngôn ngữ pretrained (NLLB-200 hoặc mBART), subword tokenization, beam search, đánh giá bằng BLEU và chrF, cùng một số failure mode vẫn âm thầm lọt vào production mà không bị phát hiện.

## Khái Niệm

![MT pipeline: tokenize → encode → decode with attention → detokenize](../assets/mt-pipeline.svg)

MT hiện đại là một transformer encoder-decoder được train trên parallel text (văn bản song ngữ căn chỉnh câu). Encoder đọc câu nguồn theo cách tokenize riêng của ngôn ngữ đó. Decoder sinh ra câu đích, từng subword một, sử dụng output của encoder thông qua cross-attention (bài 10). Decoding dùng beam search để tránh cái bẫy của greedy decoding. Output sau đó được detokenize, detruecase (khôi phục viết hoa/thường đúng chuẩn), và chấm điểm so với một reference (bản dịch tham chiếu).

Ba lựa chọn vận hành quyết định chất lượng MT trong thực tế.

- **Tokenizer.** SentencePiece BPE được train trên corpus đa ngôn ngữ. Vocabulary dùng chung giữa các ngôn ngữ chính là thứ cho phép NLLB làm được các cặp ngôn ngữ zero-shot.
- **Kích thước model.** NLLB-200 distilled 600M chạy vừa trên laptop. NLLB-200 3.3B là mặc định production được công bố chính thức. 54.5B là giới hạn trần dùng cho nghiên cứu.
- **Decoding.** Beam width 4-5 cho nội dung tổng quát. Length penalty để tránh output quá ngắn. Constrained decoding khi cần đảm bảo tính nhất quán thuật ngữ.

```figure
seq2seq-alignment
```

## Xây Dựng

### Bước 1: một lệnh gọi MT pretrained

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_id = "facebook/nllb-200-distilled-600M"
tok = AutoTokenizer.from_pretrained(model_id, src_lang="eng_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

src = "The cats are running."
inputs = tok(src, return_tensors="pt")

out = model.generate(
    **inputs,
    forced_bos_token_id=tok.convert_tokens_to_ids("fra_Latn"),
    num_beams=5,
    length_penalty=1.0,
    max_new_tokens=64,
)
print(tok.batch_decode(out, skip_special_tokens=True)[0])
```

```text
Les chats courent.
```

Có ba điều quan trọng ở đây. `src_lang` báo cho tokenizer biết dùng script và cách phân đoạn nào. `forced_bos_token_id` báo cho decoder biết cần sinh ra ngôn ngữ nào. Cả hai đều là mẹo riêng của NLLB; mBART và M2M-100 dùng quy ước riêng của chúng và không thể hoán đổi cho nhau.

### Bước 2: BLEU và chrF

BLEU đo độ trùng khớp n-gram giữa output và reference. Bốn kích thước n-gram tham chiếu (1-4), trung bình nhân (geometric mean) của các precision, cùng brevity penalty phạt output quá ngắn. Điểm số nằm trong khoảng [0, 100]. Được dùng rất phổ biến. Nhưng khá khó diễn giải: 30 BLEU là "dùng được"; 40 là "tốt"; 50 là "xuất sắc"; chênh lệch dưới 1 BLEU chỉ là nhiễu (noise).

chrF đo F-score ở cấp ký tự. Nhạy hơn với các ngôn ngữ giàu hình thái (morphologically rich) nơi BLEU đếm thiếu các match. Thường được báo cáo song song với BLEU.

```python
import sacrebleu

hypotheses = ["Les chats courent."]
references = [["Les chats courent."]]

bleu = sacrebleu.corpus_bleu(hypotheses, references)
chrf = sacrebleu.corpus_chrf(hypotheses, references)
print(f"BLEU: {bleu.score:.1f}  chrF: {chrf.score:.1f}")
```

Luôn dùng `sacrebleu`. Nó chuẩn hóa cách tokenize để điểm số có thể so sánh được giữa các paper. Tự viết công thức tính BLEU của riêng mình chính là cách tạo ra các benchmark gây hiểu lầm.

### Hệ thống đánh giá ba tầng (2026)

Đánh giá MT hiện đại dùng ba nhóm metric bổ sung cho nhau. Khi ship, hãy dùng ít nhất hai nhóm.

- **Heuristic** (BLEU, chrF). Nhanh, dựa trên reference, dễ diễn giải, nhưng không nhạy với paraphrase (diễn đạt lại). Dùng để so sánh với các kết quả cũ và phát hiện regression.
- **Learned** (COMET, BLEURT, BERTScore). Các model neural được train trên đánh giá của con người; so sánh độ tương đồng ngữ nghĩa giữa bản dịch với nguồn và reference. COMET có mức độ tương quan cao nhất với các nghiên cứu MT kể từ 2023, và là mặc định production của năm 2026 ở những nơi chất lượng thực sự quan trọng.
- **LLM-as-judge** (không cần reference). Prompt một model lớn để chấm điểm bản dịch về độ trôi chảy, độ chính xác về nội dung, giọng điệu, sự phù hợp văn hóa. GPT-4-as-judge khớp với đánh giá của con người khoảng 80% thời gian khi rubric được thiết kế tốt. Dùng cho nội dung mở, nơi không có reference nào tồn tại.

Stack thực tế của 2026: `sacrebleu` cho BLEU và chrF, `unbabel-comet` cho COMET, và một LLM được prompt để lấy tín hiệu cuối cùng hướng tới con người. Hãy hiệu chỉnh (calibrate) mỗi metric với 50-100 ví dụ được gán nhãn bởi con người trước khi tin tưởng nó trên dữ liệu production.

Các metric không cần reference (COMET-QE, BLEURT-QE, LLM-as-judge) cho phép bạn đánh giá bản dịch mà không cần reference, điều này quan trọng với các cặp ngôn ngữ hiếm, nơi bản dịch tham chiếu không hề tồn tại.

### Bước 3: những gì hỏng khi lên production

Pipeline hoạt động ở trên sẽ dịch trôi chảy 80% thời gian và âm thầm thất bại ở 20% còn lại. Các failure mode có tên riêng:

- **Hallucination.** Model bịa ra nội dung không có trong nguồn. Thường gặp với từ vựng thuộc domain xa lạ. Triệu chứng: output nghe trôi chảy nhưng khẳng định những sự thật mà nguồn không hề nói. Cách giảm thiểu: constrained decoding trên các thuật ngữ domain, review thủ công với nội dung bị quản lý chặt (regulated content), giám sát khi output dài hơn input nhiều bất thường.
- **Off-target generation.** Model dịch nhầm sang ngôn ngữ khác. NLLB đặc biệt dễ mắc lỗi này với các cặp ngôn ngữ hiếm. Cách giảm thiểu: kiểm tra lại `forced_bos_token_id` và luôn chạy kiểm tra language-ID trên output.
- **Terminology drift** (trôi thuật ngữ). "Sign up" trở thành "s'inscrire" trong tài liệu 1 và "créer un compte" trong tài liệu 2. Với UI text và các chuỗi hiển thị cho người dùng, tính nhất quán quan trọng hơn chất lượng thô. Cách giảm thiểu: glossary-constrained decoding (decoding ràng buộc theo bảng thuật ngữ) hoặc post-edit dictionary.
- **Formality mismatch** (lệch mức độ trang trọng). Tiếng Pháp "tu" so với "vous", các cấp độ lịch sự trong tiếng Nhật. Model chọn bất kỳ hình thức nào phổ biến hơn trong dữ liệu train. Với nội dung hướng tới khách hàng thì đây thường là sai. Cách giảm thiểu: prompt prefix bằng một formality token nếu model hỗ trợ, hoặc fine-tune một model nhỏ trên corpus chỉ chứa văn phong trang trọng.
- **Length explosion trên input ngắn.** Các câu input rất ngắn thường tạo ra bản dịch quá dài vì length penalty rơi thẳng đứng khi dưới khoảng 5 token nguồn. Cách giảm thiểu: đặt giới hạn max-length cứng tỷ lệ với độ dài nguồn.

### Bước 4: fine-tuning cho một domain

Các model pretrained là generalist (tổng quát). Translation cho lĩnh vực pháp lý, y tế, hoặc thoại game được hưởng lợi rõ rệt từ việc fine-tune trên dữ liệu song ngữ đúng domain. Công thức không có gì cao siêu:

```python
from transformers import Trainer, TrainingArguments
from datasets import Dataset

pairs = [
    {"src": "The defendant pleaded guilty.", "tgt": "L'accusé a plaidé coupable."},
]

ds = Dataset.from_list(pairs)


def preprocess(ex):
    return tok(
        ex["src"],
        text_target=ex["tgt"],
        truncation=True,
        max_length=128,
        padding="max_length",
    )


ds = ds.map(preprocess, remove_columns=["src", "tgt"])

args = TrainingArguments(output_dir="out", per_device_train_batch_size=4, num_train_epochs=3, learning_rate=3e-5)
Trainer(model=model, args=args, train_dataset=ds).train()
```

Một vài nghìn ví dụ song ngữ chất lượng cao đánh bại vài trăm nghìn ví dụ crawl từ web đầy nhiễu. Chất lượng dữ liệu training là đòn bẩy production lớn nhất.

## Sử Dụng

Stack production 2026 cho MT:

| Trường hợp sử dụng | Điểm khởi đầu được khuyến nghị |
|---------|---------------------------|
| Any-to-any, 200 ngôn ngữ | `facebook/nllb-200-distilled-600M` (laptop) hoặc `nllb-200-3.3B` (production) |
| Tập trung tiếng Anh, chất lượng cao, 50 ngôn ngữ | `facebook/mbart-large-50-many-to-many-mmt` |
| Chạy ngắn, inference rẻ, English-French/German/Spanish | Các model Helsinki-NLP / Marian |
| Latency-critical trên browser | Marian được ONNX-quantize (~50 MB) |
| Chất lượng tối đa, sẵn sàng trả phí | GPT-4 / Claude / Gemini với prompt translation |

LLM hiện đã vượt qua các model MT chuyên biệt trên nhiều cặp ngôn ngữ tính đến 2026, đặc biệt với nội dung mang tính idiom và ngữ cảnh dài. Đánh đổi là chi phí per-token và độ trễ. Chọn LLM khi độ dài ngữ cảnh, tính nhất quán văn phong, hoặc domain adaptation qua prompting quan trọng hơn throughput.

## Triển Khai

Lưu thành `outputs/skill-mt-evaluator.md`:

```markdown
---
name: mt-evaluator
description: Evaluate a machine translation output for shipping.
version: 1.0.0
phase: 5
lesson: 11
tags: [nlp, translation, evaluation]
---

Given a source text and a candidate translation, output:

1. Automatic score estimate. BLEU and chrF ranges you would expect. State whether a reference is available.
2. Five-point human-verifiable check list: (a) content preservation (no hallucinations), (b) correct language, (c) register / formality match, (d) terminology consistency with glossary if provided, (e) no truncation or length explosion.
3. One domain-specific issue to probe. E.g., for legal: named entities and statute citations. For medical: drug names and dosages. For UI: placeholder variables `{name}`.
4. Confidence flag. "Ship" / "Ship with review" / "Do not ship". Tie to the severity of issues found in step 2.

Refuse to ship a translation without a language-ID check on output. Refuse to evaluate without a reference unless the user explicitly opts in to reference-free scoring (COMET-QE, BLEURT-QE). Flag any content over 1000 tokens as likely needing chunked translation.
```

## Bài Tập

1. **Dễ.** Dịch một đoạn văn tiếng Anh 5 câu sang tiếng Pháp rồi dịch ngược lại tiếng Anh bằng `nllb-200-distilled-600M`. Đo xem round-trip (dịch vòng qua rồi vòng lại) gần với bản gốc đến mức nào. Bạn sẽ thấy ngữ nghĩa được bảo toàn nhưng có sự trôi dạt trong lựa chọn từ.
2. **Trung bình.** Cài đặt một bước kiểm tra language-ID trên output translation bằng `fasttext lid.176` hoặc `langdetect`. Tích hợp vào lệnh gọi MT để các trường hợp off-target generation bị bắt trước khi trả kết quả về.
3. **Khó.** Fine-tune `nllb-200-distilled-600M` trên một corpus domain gồm 5.000 cặp câu do bạn chọn. Đo BLEU trên một tập held-out trước và sau khi fine-tune. Báo cáo loại câu nào cải thiện và loại câu nào bị thụt lùi.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| BLEU | Điểm dịch thuật | N-gram precision kèm brevity penalty. [0, 100]. |
| chrF | Điểm F ký tự | F-score ở cấp ký tự. Nhạy hơn với các ngôn ngữ giàu hình thái. |
| NMT | Neural MT | Transformer encoder-decoder được train trên parallel text. Mặc định từ 2017 trở đi. |
| NLLB | No Language Left Behind | Họ model MT 200 ngôn ngữ của Meta. |
| Constrained decoding | Output có kiểm soát | Ép các token hoặc n-gram cụ thể phải xuất hiện / không được xuất hiện trong output. |
| Hallucination | Nội dung bịa đặt | Output của model không được nguồn hỗ trợ. |

## Đọc Thêm

- [Costa-jussà et al. (2022). No Language Left Behind: Scaling Human-Centered Machine Translation](https://arxiv.org/abs/2207.04672) - paper của NLLB.
- [Post (2018). A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/) - lý do vì sao `sacrebleu` là cách duy nhất đúng để báo cáo điểm BLEU.
- [Popović (2015). chrF: character n-gram F-score for automatic MT evaluation](https://aclanthology.org/W15-3049/) - paper của chrF.
- [Hugging Face MT guide](https://huggingface.co/docs/transformers/tasks/translation) - hướng dẫn fine-tuning thực hành.
