# Relation Extraction & Knowledge Graph Construction

> NER tìm ra các entity. Entity linking neo chúng lại. Relation extraction tìm ra các cạnh (edges) nối giữa chúng. Một knowledge graph là tổng hòa của các node, edge, và nguồn gốc (provenance) của chúng.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 5 · 06 (NER), Phase 5 · 25 (Entity Linking)
**Thời gian:** ~60 phút

## Vấn Đề

Một analyst đọc câu: "Tim Cook became CEO of Apple in 2011." Bốn sự thật rút ra được:

- `(Tim Cook, role, CEO)`
- `(Tim Cook, employer, Apple)`
- `(Tim Cook, start_date, 2011)`
- `(Apple, type, Organization)`

Relation Extraction (RE) biến văn bản tự do thành các triple có cấu trúc `(subject, relation, object)`. Gộp lại trên toàn bộ corpus, bạn có một knowledge graph. Gộp lại rồi truy vấn được, bạn có một nền tảng suy luận (reasoning substrate) cho RAG, phân tích dữ liệu, hoặc kiểm toán tuân thủ (compliance audits).

Vấn đề của năm 2026: LLM trích xuất relation rất "nhiệt tình". Quá nhiệt tình. Chúng hallucinate ra những triple mà văn bản gốc không hề hỗ trợ. Không có provenance, bạn không thể phân biệt triple thật với hư cấu nghe có vẻ hợp lý. Câu trả lời của năm 2026 là các pipeline kiểu AEVS: anchor-and-verify (neo và xác minh).

## Khái Niệm

![Text → triples → knowledge graph](../assets/relation-extraction.svg)

**Dạng triple.** `(subject_entity, relation_type, object_entity)`. Relation có thể đến từ một ontology đóng (Wikidata properties, FIBO, UMLS) hoặc một tập mở (kiểu OpenIE, cái gì cũng chấp nhận).

**Ba cách tiếp cận trích xuất.**

1. **Rule / pattern-based.** Hearst patterns: "X such as Y" → `(Y, isA, X)`. Cộng thêm regex thủ công. Dễ vỡ (brittle), nhưng chính xác, dễ giải thích.
2. **Supervised classifier.** Cho hai entity mention xuất hiện trong một câu, dự đoán relation từ một tập cố định. Được huấn luyện trên TACRED, ACE, KBP. Là chuẩn mực giai đoạn 2015-2022.
3. **Generative LLM.** Prompt model để nó phát ra các triple. Hoạt động ngay ra khỏi hộp (out of the box). Cần có provenance, nếu không sẽ hallucinate ra rác nghe có vẻ hợp lý.

**AEVS (Anchor-Extraction-Verification-Supplement, 2026).** Framework giảm thiểu hallucination hiện hành:

- **Anchor.** Xác định mọi entity span và relation-phrase span kèm vị trí chính xác.
- **Extract.** Sinh ra các triple được liên kết với các anchor span.
- **Verify.** Đối chiếu từng phần tử của triple ngược lại với văn bản gốc; loại bỏ bất cứ thứ gì không có căn cứ.
- **Supplement.** Một lượt rà soát độ phủ (coverage pass) để đảm bảo không có anchor span nào bị bỏ sót.

Hallucination giảm mạnh. Cần nhiều compute hơn nhưng có thể kiểm toán được (auditable).

**Sự đánh đổi giữa open và closed.**

- **Closed ontology.** Danh sách property cố định (ví dụ, hơn 11.000 property của Wikidata). Dễ đoán. Truy vấn được. Khó phát minh thêm.
- **Open IE.** Bất kỳ cụm động từ nào cũng trở thành một relation. Recall cao. Precision thấp. Truy vấn lộn xộn.

Các KG trong production thường kết hợp cả hai: dùng open IE để khám phá, sau đó canonicalize relation về một ontology đóng trước khi gộp vào graph chính.

## Xây Dựng

### Bước 1: trích xuất dựa trên pattern

```python
PATTERNS = [
    (r"(?P<s>[A-Z]\w+) (?:is|was) (?:a|an|the) (?P<o>[A-Z]?\w+)", "isA"),
    (r"(?P<s>[A-Z]\w+) (?:is|was) born in (?P<o>\w+)", "bornIn"),
    (r"(?P<s>[A-Z]\w+) works? (?:at|for) (?P<o>[A-Z]\w+)", "worksAt"),
    (r"(?P<s>[A-Z]\w+) founded (?P<o>[A-Z]\w+)", "founded"),
]
```

Xem `code/main.py` để có bộ extractor mẫu (toy extractor) đầy đủ. Hearst pattern vẫn được sử dụng trong các pipeline chuyên biệt theo domain vì chúng dễ debug.

### Bước 2: phân loại relation có giám sát (supervised)

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tok = AutoTokenizer.from_pretrained("Babelscape/rebel-large")
model = AutoModelForSequenceClassification.from_pretrained("Babelscape/rebel-large")

text = "Tim Cook was born in Alabama. He later became CEO of Apple."
encoded = tok(text, return_tensors="pt", truncation=True)
output = model.generate(**encoded, max_length=200)
triples = tok.batch_decode(output, skip_special_tokens=False)
```

REBEL là một relation extractor kiểu seq2seq: đưa văn bản vào, nhận triple ra, đã ở dạng Wikidata property id sẵn. Được fine-tune trên dữ liệu distant-supervision. Là baseline open-weights chuẩn.

### Bước 3: trích xuất bằng LLM-prompted kèm anchoring

```python
prompt = f"""Extract (subject, relation, object) triples from the text.
For each triple, include the exact character span in the source text.

Text: {text}

Output JSON:
[{{"subject": {{"text": "...", "span": [start, end]}},
   "relation": "...",
   "object": {{"text": "...", "span": [start, end]}}}}, ...]

Only include triples fully supported by the text. No inference beyond what is stated.
"""
```

Xác minh mọi span trả về so với văn bản gốc. Loại bỏ bất cứ trường hợp nào mà `text[start:end] != triple_entity`. Đây là bước "verify" của AEVS ở dạng tối giản nhất.

### Bước 4: canonicalize về một ontology đóng

```python
RELATION_MAP = {
    "is the CEO of": "P169",       # "chief executive officer"
    "was born in":   "P19",         # "place of birth"
    "founded":        "P112",       # "founded by" (inverted subject/object)
    "works at":       "P108",       # "employer"
}


def canonicalize(relation):
    rel_low = relation.lower().strip()
    if rel_low in RELATION_MAP:
        return RELATION_MAP[rel_low]
    return None   # drop unmapped open relations or route to manual review
```

Canonicalization thường chiếm 60-80% công sức kỹ thuật. Hãy dành ngân sách (budget) cho việc này.

### Bước 5: xây một graph nhỏ và truy vấn

```python
triples = extract(text)
graph = {}
for s, r, o in triples:
    graph.setdefault(s, []).append((r, o))


def neighbors(node, relation=None):
    return [(r, o) for r, o in graph.get(node, []) if relation is None or r == relation]


print(neighbors("Tim Cook", relation="P108"))    # -> [(P108, Apple)]
```

Đây là đơn vị nguyên tử (atom) của mọi hệ thống RAG-over-KG. Mở rộng quy mô bằng RDF triple store (Blazegraph, Virtuoso), property graph (Neo4j), hoặc vector-augmented graph store.

## Cạm Bẫy

- **Coreference trước RE.** "He founded Apple", RE cần biết "he" là ai. Chạy coref trước (lesson 24).
- **Canonicalization entity.** "Apple Inc" và "Apple" phải resolve về cùng một node. Entity linking trước (lesson 25).
- **Triple bị hallucinate.** LLM phát ra những triple mà văn bản không hỗ trợ. Bắt buộc thực hiện span verification.
- **Trôi dạt trong canonicalization relation.** Các relation từ Open IE không nhất quán ("was born in," "came from," "is a native of"). Phải gộp về canonical id, nếu không graph sẽ không truy vấn được.
- **Lỗi thời gian (temporal).** "Tim Cook is CEO of Apple", đúng ở hiện tại, sai vào năm 2005. Nhiều relation bị giới hạn theo thời gian. Dùng qualifier (`P580` start time, `P582` end time trong Wikidata).
- **Lệch domain.** REBEL được huấn luyện trên Wikipedia. Văn bản pháp lý, y tế, khoa học thường cần các model RE được fine-tune riêng theo domain.

## Sử Dụng

Bộ công cụ của năm 2026:

| Tình huống | Lựa chọn |
|-----------|------|
| Production nhanh, domain tổng quát | REBEL hoặc LlamaPred kèm canonicalization theo Wikidata |
| Chuyên biệt theo domain (biomed, legal) | SciREX-style domain fine-tune + ontology tùy chỉnh |
| LLM-prompted, output có kiểm toán | Pipeline AEVS: anchor → extract → verify → supplement |
| IE tin tức khối lượng lớn | Pattern-based + supervised kết hợp (hybrid) |
| Xây KG từ đầu | Open IE + lượt canonicalization thủ công |
| KG theo thời gian (temporal) | Trích xuất kèm qualifier (start/end time, point in time) |

Mẫu tích hợp: NER → coref → entity linking → relation extraction → ontology mapping → graph load. Mỗi giai đoạn là một cổng kiểm soát chất lượng (quality gate) tiềm năng.

## Triển Khai

Lưu thành `outputs/skill-re-designer.md`:

```markdown
---
name: re-designer
description: Design a relation extraction pipeline with provenance and canonicalization.
version: 1.0.0
phase: 5
lesson: 26
tags: [nlp, relation-extraction, knowledge-graph]
---

Given a corpus (domain, language, volume) and downstream use (KG-RAG, analytics, compliance), output:

1. Extractor. Pattern-based / supervised / LLM / AEVS hybrid. Reason tied to precision vs recall target.
2. Ontology. Closed property list (Wikidata / domain) or open IE with canonicalization pass.
3. Provenance. Every triple carries source char-span + doc id. Non-negotiable for audit.
4. Merge strategy. Canonical entity id + relation id + temporal qualifiers; dedup policy.
5. Evaluation. Precision / recall on 200 hand-labelled triples + hallucination-rate on LLM-extracted sample.

Refuse any LLM-based RE pipeline without span verification (source provenance). Refuse open-IE output flowing into a production graph without canonicalization. Flag pipelines with no temporal qualifier on time-bounded relations (employer, spouse, position).
```

## Bài Tập

1. **Dễ.** Chạy pattern extractor trong `code/main.py` trên 5 câu từ bài báo tin tức. Kiểm tra thủ công độ precision.
2. **Trung bình.** Dùng REBEL (hoặc một LLM nhỏ) trên cùng các câu đó. So sánh các triple. Extractor nào có precision cao hơn? Recall cao hơn?
3. **Khó.** Xây pipeline AEVS: trích xuất bằng LLM + verify span so với nguồn. Đo tỷ lệ hallucination trước và sau bước verify trên 50 câu kiểu Wikipedia.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Triple | Subject-relation-object | Bộ ba `(s, r, o)` là đơn vị nguyên tử của một KG. |
| Open IE | Trích xuất bất cứ thứ gì | Các cụm relation theo từ vựng mở; recall cao, precision thấp. |
| Closed ontology | Schema cố định | Tập giới hạn các loại relation (Wikidata, UMLS, FIBO). |
| Canonicalization | Chuẩn hóa mọi thứ | Ánh xạ tên bề mặt / relation về canonical id. |
| AEVS | Trích xuất có căn cứ (grounded) | Pipeline Anchor-Extraction-Verification-Supplement (2026). |
| Provenance | Liên kết nguồn-sự-thật | Mỗi triple mang theo một doc id + char-span về nguồn của nó. |
| Distant supervision | Nhãn giá rẻ | Căn chỉnh văn bản với một KG có sẵn để tạo dữ liệu huấn luyện. |

## Đọc Thêm

- [Mintz et al. (2009). Distant supervision for relation extraction without labeled data](https://www.aclweb.org/anthology/P09-1113.pdf) — bài báo về distant-supervision.
- [Huguet Cabot, Navigli (2021). REBEL: Relation Extraction By End-to-end Language generation](https://aclanthology.org/2021.findings-emnlp.204.pdf) — "con ngựa thồ" seq2seq RE.
- [Wadden et al. (2019). Entity, Relation, and Event Extraction with Contextualized Span Representations (DyGIE++)](https://arxiv.org/abs/1909.03546) — IE kết hợp (joint IE).
- [AEVS — Anchor-Extraction-Verification-Supplement framework](https://www.mdpi.com/2073-431X/15/3/178) — thiết kế giảm thiểu hallucination năm 2026.
- [Wikidata SPARQL tutorial](https://www.wikidata.org/wiki/Wikidata:SPARQL_tutorial) — truy vấn graph chuẩn.
