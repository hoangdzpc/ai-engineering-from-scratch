# Coreference Resolution

> "She called him. He did not answer. The doctor was at lunch." Ba lượt nhắc đến chỉ hai người, mà không ai được gọi tên cả. Coreference resolution là bài toán tìm ra "ai là ai".

**Loại:** Learn
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 5 · 06 (NER), Phase 5 · 07 (POS & Parsing)
**Thời lượng:** ~60 phút

## Bài toán

Hãy thử trích xuất mọi lượt nhắc đến Apple Inc. trong một bài báo 300 từ. Dễ khi bài viết ghi thẳng "Apple". Khó khi nó viết "the company", "they", "Cupertino's technology giant", hay "Jobs's firm". Nếu không resolve (quy về) các mention này về cùng một entity, pipeline NER của bạn sẽ bỏ sót 60-80% số lượt nhắc đến.

Coreference resolution liên kết mọi biểu thức cùng chỉ về một entity trong thế giới thực thành một cluster. Đây là lớp keo nối giữa NLP ở mức bề mặt (NER, parsing) với các bài toán semantic ở tầng sau (IE, QA, summarization, KG).

Vì sao nó quan trọng trong năm 2026:

- Summarization: "The CEO announced..." so với "Tim Cook announced..." — bản tóm tắt nên gọi đích danh vị CEO đó.
- Question answering: "Who did she call?" đòi hỏi phải resolve được "she" là ai.
- Information extraction: một knowledge graph có "PER1 founded Apple" và "Jobs founded Apple" là hai entry riêng biệt thì đó là sai.
- Multi-document IE: gộp các mention nằm rải rác ở nhiều bài báo khác nhau về cùng một sự kiện chính là cross-document coreference.

## Khái niệm

![Coreference clustering: mentions → entities](../assets/coref.svg)

**Bài toán.** Đầu vào: một document. Đầu ra: một cách gom cụm (clustering) các mention (các đoạn text/span), mỗi cluster chỉ về một entity.

**Các loại mention.**

- **Named entity.** "Tim Cook"
- **Nominal.** "the CEO", "the company"
- **Pronominal.** "he", "she", "they", "it"
- **Appositive.** "Tim Cook, Apple's CEO,"

**Các kiến trúc.**

1. **Rule-based (Hobbs, 1978).** Resolve pronoun dựa trên syntactic tree, dùng các luật ngữ pháp. Baseline tốt. Đáng ngạc nhiên là rất khó để vượt qua trên bài toán pronoun.
2. **Mention-pair classifier.** Với mọi cặp mention (m_i, m_j), dự đoán xem chúng có corefer (cùng chỉ một thứ) hay không. Gom cluster bằng transitive closure (tính bắc cầu). Chuẩn phổ biến trước năm 2016.
3. **Mention-ranking.** Với mỗi mention, xếp hạng các antecedent (mention đứng trước, "tiền ngữ") ứng viên (bao gồm cả khả năng "không có antecedent"). Chọn ứng viên đứng đầu.
4. **Span-based end-to-end (Lee et al., 2017).** Dùng transformer encoder. Liệt kê toàn bộ span ứng viên đến một độ dài giới hạn. Dự đoán điểm số mention. Dự đoán xác suất antecedent cho từng span. Gom cluster theo kiểu greedy. Đây là lựa chọn mặc định hiện đại.
5. **Generative (2024+).** Prompt một LLM: "List every pronoun in this text and its antecedent." Hoạt động tốt với các case dễ, nhưng gặp khó khi document dài và khi referent hiếm gặp.

**Các metric đánh giá.** Có năm metric chuẩn (MUC, B³, CEAF, BLANC, LEA) vì không một metric đơn lẻ nào nắm bắt được đầy đủ chất lượng clustering. Người ta thường báo cáo trung bình của ba metric đầu như CoNLL F1. State-of-the-art năm 2026 trên CoNLL-2012: khoảng 83 F1.

**Các case khó điển hình.**

- Definite description (cụm danh từ xác định) chỉ về entity đã được giới thiệu từ nhiều trang trước.
- Bridging anaphora ("the wheels" → một chiếc xe đã được nhắc đến trước đó).
- Zero anaphora (tham chiếu ẩn, không có từ chỉ) ở các ngôn ngữ như tiếng Trung và tiếng Nhật.
- Cataphora (pronoun đứng trước referent mà nó chỉ về): "When **she** walked in, Mary smiled."

## Thực hành

### Bước 1: Coreference neural pretrained (AllenNLP / spaCy-experimental)

```python
import spacy
nlp = spacy.load("en_coreference_web_trf")   # experimental model
doc = nlp("Apple announced new products. The company said they would ship soon.")
for cluster in doc._.coref_clusters:
    print(cluster, "->", [m.text for m in cluster])
```

Với một document dài hơn, bạn sẽ nhận được kết quả kiểu:
- Cluster 1: [Apple, The company, they]
- Cluster 2: [new products]

### Bước 2: Rule-based pronoun resolver (để học)

Xem `code/main.py` để có một cài đặt chỉ dùng stdlib:

1. Trích mention: named entity (các span viết hoa), pronoun (tra bảng từ điển), definite description ("the X").
2. Với mỗi pronoun, xét K mention trước đó gần nhất và chấm điểm chúng dựa trên:
   - sự tương hợp giới tính/số (heuristic)
   - độ gần (càng gần càng được ưu tiên)
   - vai trò cú pháp (subject được ưu tiên)
3. Liên kết với antecedent có điểm cao nhất.

Không thể cạnh tranh với các mô hình neural. Nhưng nó cho thấy rõ không gian tìm kiếm và những quyết định mà một mô hình end-to-end phải đưa ra.

### Bước 3: Dùng LLM cho coreference

```python
prompt = f"""Text: {text}

List every pronoun and noun phrase that refers to a person or company.
Cluster them by what they refer to. Output JSON:
[{{"entity": "Apple", "mentions": ["Apple", "the company", "it"]}}, ...]
"""
```

Có hai kiểu lỗi cần lưu ý. Thứ nhất, LLM có xu hướng over-merge (gộp nhầm, ví dụ "him" và "her" đang chỉ hai người khác nhau lại bị gộp chung). Thứ hai, LLM có thể âm thầm bỏ sót mention trong các document dài. Luôn luôn xác minh lại bằng các kiểm tra span-offset.

### Bước 4: Đánh giá

Script chuẩn conll-2012 tính MUC, B³, CEAF-φ4 và báo cáo giá trị trung bình. Với một eval nội bộ, hãy bắt đầu bằng precision và recall ở mức span trên tập test đã gán nhãn, sau đó thêm F1 cho việc linking mention.

## Cạm bẫy

- **Singleton explosion.** Một số hệ thống báo cáo mỗi mention là một cluster riêng lẻ. B³ khá dễ dãi với lỗi này. MUC thì trừng phạt nó nặng. Luôn kiểm tra cả ba metric.
- **Pronoun trong context dài.** Hiệu năng giảm khoảng 15 F1 với document trên 2.000 token. Hãy chunk (chia nhỏ) cẩn thận.
- **Giả định về giới tính.** Các luật gender hard-code sẽ gãy với referent phi nhị giới, tổ chức, động vật. Nên dùng mô hình học được hoặc chấm điểm trung tính.
- **LLM bị drift trên document dài.** Một lệnh gọi API đơn lẻ không thể gom cluster mention một cách đáng tin cậy trên hơn 50 đoạn văn. Hãy dùng sliding-window kết hợp merge.

## Ứng dụng

Stack năm 2026:

| Tình huống | Lựa chọn |
|-----------|------|
| Tiếng Anh, single document | `en_coreference_web_trf` (spaCy-experimental) hoặc AllenNLP neural coref |
| Đa ngôn ngữ | SpanBERT / XLM-R huấn luyện trên OntoNotes hoặc Multilingual CoNLL |
| Cross-document event coref | Các mô hình end-to-end chuyên biệt (SOTA 2025-26) |
| Baseline nhanh bằng LLM | GPT-4o / Claude với prompt coref theo structured-output |
| Hệ thống hội thoại production | Fallback rule-based + primary neural + review thủ công cho các slot quan trọng |

Pattern tích hợp phổ biến năm 2026: chạy NER trước, chạy coref, rồi merge cluster của coref vào các entity của NER. Các tác vụ ở tầng sau sẽ nhìn thấy một entity cho mỗi cluster, chứ không phải một entity cho mỗi mention.

## Đóng gói

Lưu thành `outputs/skill-coref-picker.md`:

```markdown
---
name: coref-picker
description: Pick a coreference approach, evaluation plan, and integration strategy.
version: 1.0.0
phase: 5
lesson: 24
tags: [nlp, coref, information-extraction]
---

Given a use case (single-doc / multi-doc, domain, language), output:

1. Approach. Rule-based / neural span-based / LLM-prompted / hybrid. One-sentence reason.
2. Model. Named checkpoint if neural.
3. Integration. Order of operations: tokenize → NER → coref → downstream task.
4. Evaluation. CoNLL F1 (MUC + B³ + CEAF-φ4 average) on held-out set + manual cluster review on 20 documents.

Refuse LLM-only coref for documents over 2,000 tokens without sliding-window merge. Refuse any pipeline that runs coref without a mention-level precision-recall report. Flag gender-heuristic systems deployed in demographically diverse text.
```

## Bài tập

1. **Dễ.** Chạy rule-based resolver trong `code/main.py` trên 5 đoạn văn tự tạo. Đo độ chính xác của việc link mention so với ground truth.
2. **Trung bình.** Dùng một mô hình neural coref pretrained trên một bài báo tin tức. So sánh các cluster nó tạo ra với annotation thủ công của bạn. Nó đã sai ở đâu?
3. **Khó.** Xây dựng một pipeline NER được tăng cường bởi coref: chạy NER trước, sau đó merge qua các cluster coref. Đo mức cải thiện độ bao phủ entity (entity-coverage) so với chỉ dùng NER, trên 100 bài báo.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Mention | Một lượt nhắc đến | Một span text chỉ về một entity (tên riêng, pronoun, cụm danh từ). |
| Antecedent | "Nó" (it) đang chỉ về cái gì | Mention đứng trước mà một mention đứng sau corefer (cùng chỉ) tới. |
| Cluster | Các mention của một entity | Tập hợp các mention cùng chỉ về một entity trong thế giới thực. |
| Anaphora | Tham chiếu ngược | Mention đứng sau chỉ về mention đứng trước ("he" → "John"). |
| Cataphora | Tham chiếu xuôi | Mention đứng trước chỉ về mention đứng sau ("When he arrived, John..."). |
| Bridging | Tham chiếu ngầm định | "I bought a car. The wheels were bad." (wheels ở đây là của chính chiếc xe đó.) |
| CoNLL F1 | Con số trên leaderboard | Trung bình của các điểm F1 của MUC, B³, CEAF-φ4. |

## Đọc thêm

- [Jurafsky & Martin, SLP3 Ch. 26 — Coreference Resolution and Entity Linking](https://web.stanford.edu/~jurafsky/slp3/26.pdf), chương sách giáo khoa kinh điển.
- [Lee et al. (2017). End-to-end Neural Coreference Resolution](https://arxiv.org/abs/1707.07045), phương pháp span-based end-to-end.
- [Joshi et al. (2020). SpanBERT](https://arxiv.org/abs/1907.10529), phương pháp pretraining giúp cải thiện coref.
- [Pradhan et al. (2012). CoNLL-2012 Shared Task](https://aclanthology.org/W12-4501/), bộ benchmark chuẩn.
- [Hobbs (1978). Resolving Pronoun References](https://www.sciencedirect.com/science/article/pii/0024384178900064), tác phẩm kinh điển về rule-based.
