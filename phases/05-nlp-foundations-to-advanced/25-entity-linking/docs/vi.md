# Entity Linking & Disambiguation

> NER tìm ra "Paris." Entity linking sẽ quyết định: Paris, France? Paris Hilton? Paris, Texas? Paris (hoàng tử thành Troy)? Không có linking, knowledge graph của bạn vẫn mù mờ, chưa xác định rõ.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 5 · 06 (NER), Phase 5 · 24 (Coreference Resolution)
**Time:** ~60 phút

## Vấn Đề

Một câu viết: "Jordan beat the press." NER của bạn gắn nhãn "Jordan" là PERSON. Tốt. Nhưng là Jordan *nào*?

- Michael Jordan (bóng rổ)?
- Michael B. Jordan (diễn viên)?
- Michael I. Jordan (giáo sư ML ở Berkeley, đúng vậy, sự nhầm lẫn này có thật trong các paper ML)?
- Jordan (tên quốc gia)?
- Jordan (tên riêng tiếng Hebrew)?

Entity linking (EL) giải quyết vấn đề này bằng cách gán mỗi mention về một mục duy nhất trong knowledge base: Wikidata, Wikipedia, DBpedia, hoặc KB riêng của domain bạn. Có hai subtask:

1. **Candidate generation.** Với "Jordan," những KB entry nào là khả thi?
2. **Disambiguation.** Dựa vào context, candidate nào là đúng?

Cả hai bước đều có thể học được (learnable). Cả hai đều có benchmark riêng. Pipeline kết hợp đã ổn định suốt một thập kỷ, điều thay đổi là chất lượng của bộ disambiguator.

## Khái Niệm

![Entity linking pipeline: mention → candidates → disambiguated entity](../assets/entity-linking.svg)

**Candidate generation.** Với mention ở dạng surface form ("Jordan"), tra cứu candidate trong một alias index. Từ điển alias của Wikipedia bao phủ hầu hết các named entity: "JFK" → John F. Kennedy, Jacqueline Kennedy, sân bay JFK, phim JFK. Một index điển hình trả về 10-30 candidate cho mỗi mention.

**Disambiguation: ba cách tiếp cận.**

1. **Prior + context (Milne & Witten, 2008).** `P(entity | mention) × context-similarity(entity, text)`. Hoạt động tốt, nhanh, không cần training.
2. **Embedding-based (ESS / REL / Blink).** Encode mention + context. Encode phần mô tả của từng candidate. Chọn candidate có cosine cao nhất. Đây là lựa chọn mặc định trong giai đoạn 2020-2024.
3. **Generative (GENRE, 2021; LLM-based, 2023+).** Decode tên chính tắc (canonical name) của entity theo từng token. Bị ràng buộc (constrained) vào một trie chứa các tên entity hợp lệ, nên output luôn đảm bảo là một KB id hợp lệ.

**End-to-end vs pipeline.** Các model hiện đại (ELQ, BLINK, ExtEnD, GENRE) chạy NER + candidate generation + disambiguation trong một lượt duy nhất. Hệ thống dạng pipeline vẫn thống trị trong production vì bạn có thể hoán đổi (swap) từng component riêng lẻ.

### Hai phép đo

- **Mention recall (candidate gen).** Tỷ lệ các gold mention mà KB entry đúng xuất hiện trong danh sách candidate. Đây là sàn (floor) cho cả pipeline.
- **Disambiguation accuracy / F1.** Với candidate đúng đã có sẵn, tỷ lệ top-1 chọn đúng là bao nhiêu.

Luôn báo cáo cả hai. Một hệ thống có 99% disambiguation accuracy nhưng chỉ 80% candidate recall thực chất là một pipeline chỉ đạt 80%.

## Xây Dựng

### Bước 1: xây alias index từ Wikipedia redirects

```python
alias_to_entities = {
    "jordan": ["Q41421 (Michael Jordan)", "Q810 (Jordan, country)", "Q254110 (Michael B. Jordan)"],
    "paris":  ["Q90 (Paris, France)", "Q663094 (Paris, Texas)", "Q55411 (Paris Hilton)"],
    "apple":  ["Q312 (Apple Inc.)", "Q89 (apple, fruit)"],
}
```

Dữ liệu alias của Wikipedia: khoảng 18 triệu cặp (alias, entity). Tải từ Wikidata dump. Lưu dưới dạng inverted index.

### Bước 2: disambiguation dựa trên context

```python
def disambiguate(mention, context, alias_index, entity_desc):
    candidates = alias_index.get(mention.lower(), [])
    if not candidates:
        return None, 0.0
    context_words = set(tokenize(context))
    best, best_score = None, -1
    for entity_id in candidates:
        desc_words = set(tokenize(entity_desc[entity_id]))
        union = len(context_words | desc_words)
        score = len(context_words & desc_words) / union if union else 0.0
        if score > best_score:
            best, best_score = entity_id, score
    return best, best_score
```

Jaccard overlap ở đây chỉ mang tính minh họa (toy). Thay bằng cosine similarity trên embeddings (xem `code/main.py` bước 2 để có phiên bản dùng transformer).

### Bước 3: embedding-based (kiểu BLINK)

```python
from sentence_transformers import SentenceTransformer
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed_mention(text, mention_span):
    start, end = mention_span
    marked = f"{text[:start]} [MENTION] {text[start:end]} [/MENTION] {text[end:]}"
    return encoder.encode([marked], normalize_embeddings=True)[0]

def embed_entity(entity_id, description):
    return encoder.encode([f"{entity_id}: {description}"], normalize_embeddings=True)[0]
```

Tại thời điểm index, embed từng KB entity một lần. Tại thời điểm query, embed mention + context một lần, tính dot-product với candidate pool, chọn giá trị lớn nhất.

### Bước 4: generative entity linking (khái niệm)

GENRE decode Wikipedia title của entity theo từng ký tự. Constrained decoding (xem lesson 20) đảm bảo chỉ những title hợp lệ mới được xuất ra. Tích hợp chặt chẽ với một trie dựa trên KB. Hậu duệ hiện đại của nó là REL-GEN và LLM-prompted EL với structured output.

```python
prompt = f"""Text: {text}
Mention: {mention}
List the best Wikipedia title for this mention.
Respond with JSON: {{"title": "..."}}"""
```

Kết hợp với một whitelist (Outlines `choice`), đây là pipeline EL đơn giản nhất để triển khai trong năm 2026.

### Bước 5: đánh giá trên AIDA-CoNLL

AIDA-CoNLL là benchmark EL chuẩn: 1.393 bài báo Reuters, 34 nghìn mention, các entity thuộc Wikipedia. Báo cáo in-KB accuracy (`P@1`) và tỷ lệ phát hiện NIL (out-of-KB NIL-detection rate).

## Cạm Bẫy

- **Xử lý NIL.** Một số mention không nằm trong KB (entity mới xuất hiện, người ít được biết đến). Hệ thống phải dự đoán NIL thay vì đoán bừa một entity sai. Được đo lường riêng.
- **Lỗi mention boundary.** NER ở bước trước bỏ sót một phần span ("Bank of America" chỉ được gắn nhãn là "Bank"). Recall của EL bị giảm.
- **Popularity bias.** Các hệ thống được train có xu hướng dự đoán quá mức cho các entity phổ biến. Một mention "Michael I. Jordan" trong một paper ML thường bị link về Jordan cầu thủ bóng rổ.
- **Cross-lingual EL.** Ánh xạ các mention trong văn bản tiếng Trung sang các entity tiếng Anh của Wikipedia. Cần một multilingual encoder hoặc một bước dịch (translation step).
- **KB staleness (KB lỗi thời).** Các công ty, sự kiện, người mới không có trong Wikipedia dump của năm ngoái. Pipeline production cần một vòng lặp refresh (refresh loop).

## Áp Dụng

Bộ công cụ năm 2026:

| Tình huống | Lựa chọn |
|-----------|------|
| Tiếng Anh thông dụng + Wikipedia | BLINK hoặc REL |
| Cross-lingual, KB = Wikipedia | mGENRE |
| Thân thiện với LLM, ít mention/ngày | Prompt Claude/GPT-4 kèm danh sách candidate + constrained JSON |
| KB đặc thù theo domain (y tế, pháp lý) | BERT tùy chỉnh với KB-aware retrieval + fine-tune trên bộ dữ liệu kiểu AIDA của domain |
| Độ trễ cực thấp | Chỉ dùng exact-match prior (baseline Milne-Witten) |
| Research SOTA | GENRE / ExtEnD / generative LLM-EL |

Pattern production được triển khai vào năm 2026: NER → coref → EL trên từng mention → gộp (collapse) các cluster về một entity chính tắc duy nhất cho mỗi cluster. Output: một KB id cho mỗi entity trong tài liệu, không phải một cho mỗi mention.

## Đóng Gói

Lưu thành `outputs/skill-entity-linker.md`:

```markdown
---
name: entity-linker
description: Design an entity linking pipeline — KB, candidate generator, disambiguator, evaluation.
version: 1.0.0
phase: 5
lesson: 25
tags: [nlp, entity-linking, knowledge-graph]
---

Given a use case (domain KB, language, volume, latency budget), output:

1. Knowledge base. Wikidata / Wikipedia / custom KB. Version date. Refresh cadence.
2. Candidate generator. Alias-index, embedding, or hybrid. Target mention recall @ K.
3. Disambiguator. Prior + context, embedding-based, generative, or LLM-prompted.
4. NIL strategy. Threshold on top score, classifier, or explicit NIL candidate.
5. Evaluation. Mention recall @ 30, top-1 accuracy, NIL-detection F1 on held-out set.

Refuse any EL pipeline without a mention-recall baseline (you cannot evaluate a disambiguator without knowing candidate gen surfaced the right entity). Refuse any pipeline using LLM-prompted EL without constrained output to valid KB ids. Flag systems where popularity bias affects minority entities (e.g. name-clashes) without domain fine-tuning.
```

## Bài Tập

1. **Dễ.** Implement bộ disambiguator prior+context trong `code/main.py` trên 10 mention mơ hồ (Paris, Jordan, Apple). Gán nhãn thủ công entity đúng. Đo accuracy.
2. **Trung bình.** Encode 50 mention mơ hồ bằng một sentence transformer. Embed phần mô tả của từng candidate. So sánh disambiguation dựa trên embedding với Jaccard context overlap.
3. **Khó.** Xây một domain KB gồm 1.000 entity (ví dụ: nhân viên + sản phẩm trong công ty bạn). Implement NER + EL end-to-end. Đo precision và recall trên 100 câu held-out.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Entity linking (EL) | Link tới Wikipedia | Ánh xạ một mention về một mục KB duy nhất. |
| Candidate generation | Ai có thể là người này? | Trả về một shortlist các mục KB khả thi cho một mention. |
| Disambiguation | Chọn đúng cái | Chấm điểm các candidate dựa vào context, chọn ra người thắng cuộc. |
| Alias index | Bảng tra cứu | Ánh xạ từ surface form sang các candidate entity. |
| NIL | Không có trong KB | Dự đoán tường minh rằng không có mục KB nào khớp. |
| KB | Knowledge base | Wikidata, Wikipedia, DBpedia, hoặc KB riêng của domain bạn. |
| AIDA-CoNLL | Bộ benchmark | 1.393 bài báo Reuters kèm các gold entity link. |

## Đọc Thêm

- [Milne, Witten (2008). Learning to Link with Wikipedia](https://www.cs.waikato.ac.nz/~ihw/papers/08-DM-IHW-LearningToLinkWithWikipedia.pdf), cách tiếp cận prior+context nền tảng.
- [Wu et al. (2020). Zero-shot Entity Linking with Dense Entity Retrieval (BLINK)](https://arxiv.org/abs/1911.03814), công cụ chủ lực dựa trên embedding.
- [De Cao et al. (2021). Autoregressive Entity Retrieval (GENRE)](https://arxiv.org/abs/2010.00904), generative EL với constrained decoding.
- [Hoffart et al. (2011). Robust Disambiguation of Named Entities in Text (AIDA)](https://www.aclweb.org/anthology/D11-1072.pdf), paper của bộ benchmark.
- [REL: An Entity Linker Standing on the Shoulders of Giants (2020)](https://arxiv.org/abs/2006.01969), bộ công cụ production mã nguồn mở.
