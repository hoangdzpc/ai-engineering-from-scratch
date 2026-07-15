# Long-Context Evaluation — NIAH, RULER, LongBench, MRCR

> Gemini 3 Pro quảng cáo context window 10M token. Ở mức 1M token, MRCR 8-needle rớt xuống còn 26.3%. Con số quảng cáo không đồng nghĩa với con số dùng được. Long-context evaluation cho bạn biết dung lượng thực tế của model mà bạn đang triển khai.

**Loại:** Học
**Ngôn ngữ:** Python
**Kiến thức cần trước:** Phase 5 · 13 (Question Answering), Phase 5 · 23 (Chunking Strategies)
**Thời lượng:** ~60 phút

## Vấn Đề

Bạn có một hợp đồng dài 200 trang. Model tuyên bố context window 1M token. Bạn dán toàn bộ hợp đồng vào và hỏi: "Điều khoản chấm dứt hợp đồng là gì?" Model trả lời, nhưng câu trả lời lại lấy từ trang bìa vì điều khoản chấm dứt nằm sâu ở vị trí 120k token, vượt qua ngưỡng mà model thực sự còn "chú ý" tới.

Đây chính là khoảng cách năng lực context (context-capacity gap) của năm 2026. Spec sheet nói 1M hoặc 10M. Thực tế chỉ có 60-70% con số đó là dùng được, và mức "dùng được" còn tùy vào loại task.

- **Retrieval (single needle in haystack):** gần như hoàn hảo cho đến mức tối đa đã quảng cáo, ở các model frontier.
- **Multi-hop / aggregation:** giảm mạnh sau ngưỡng ~128k trên phần lớn model.
- **Reasoning trên các fact rải rác:** là task đầu tiên bị hỏng.

Long-context evaluation đo các trục này. Bài học này sẽ gọi tên các benchmark, cho biết mỗi benchmark thực sự đo cái gì, và cách bạn tự xây một bài test needle riêng cho domain của mình.

## Khái Niệm

![NIAH baseline, RULER multi-task, LongBench holistic](../assets/long-context-eval.svg)

**Needle-in-a-Haystack (NIAH, 2023).** Đặt một fact (ví dụ: "từ khóa bí mật là pineapple") ở một độ sâu (depth) có kiểm soát trong một context dài. Yêu cầu model truy xuất lại fact đó. Quét (sweep) qua các mức depth × length. Đây là benchmark long-context nguyên bản. Các model frontier hiện nay đã bão hòa (saturate) bài test này, nó là điều kiện cần nhưng chưa đủ để đánh giá.

**RULER (Nvidia, 2024).** 13 loại task trải trên 4 nhóm: retrieval (single-key / multi-key / multi-value), multi-hop tracing (variable tracking), aggregation (đếm tần suất từ chung), QA. Có thể cấu hình độ dài context (từ 4k đến 128k+). Bộc lộ những model đã bão hòa NIAH nhưng lại thất bại ở multi-hop. Trong bản phát hành 2024, chỉ một nửa trong số 17 model tuyên bố hỗ trợ context 32k+ là còn giữ được chất lượng ở mức 32k.

**LongBench v2 (2024).** 503 câu hỏi trắc nghiệm, context dài 8k-2M từ, sáu nhóm task: single-doc QA, multi-doc QA, long in-context learning, long dialogue, code repo, long structured data. Đây là benchmark dùng để đánh giá hành vi long-context trong tình huống thực tế, sát với production.

**MRCR (Multi-Round Coreference Resolution).** Đánh giá khả năng phân giải đồng tham chiếu (coreference) đa lượt ở quy mô lớn. Có các biến thể 8-needle, 24-needle, 100-needle. Cho thấy model có thể "xử lý cùng lúc" tối đa bao nhiêu fact trước khi attention bị suy giảm.

**NoLiMa.** "Non-lexical needle" (needle phi từ vựng). Needle và câu hỏi không có bất kỳ sự trùng lặp từ ngữ nào trên bề mặt; việc truy xuất đòi hỏi một bước suy luận ngữ nghĩa (semantic reasoning). Khó hơn NIAH.

**HELMET.** Ghép nhiều tài liệu lại với nhau, đặt câu hỏi về một tài liệu bất kỳ trong số đó. Kiểm tra khả năng chú ý có chọn lọc (selective attention).

**BABILong.** Nhúng các chuỗi suy luận bAbI vào bên trong các đoạn "haystack" không liên quan. Kiểm tra khả năng suy luận-trong-haystack, chứ không chỉ đơn thuần là retrieval.

### Cần báo cáo những gì

- **Context window được quảng cáo.** Con số ghi trên spec sheet.
- **Độ dài retrieval thực dụng (effective).** Ngưỡng pass của NIAH tại một mức ngưỡng nào đó (ví dụ 90%).
- **Độ dài reasoning thực dụng (effective).** Ngưỡng pass của multi-hop hoặc aggregation tại mức ngưỡng đó.
- **Đường cong suy giảm (degradation curve).** Độ chính xác theo độ dài context, vẽ riêng cho từng loại task.

Hai con số cần có trên spec sheet của bạn: retrieval-effective và reasoning-effective. Thông thường, reasoning-effective chỉ bằng 25-50% con số context window được quảng cáo.

## Xây Dựng

### Bước 1: một bài NIAH tùy chỉnh cho domain của bạn

Xem `code/main.py`. Khung sườn như sau:

```python
def build_haystack(filler_text, needle, depth_ratio, total_tokens):
    if not (0.0 <= depth_ratio <= 1.0):
        raise ValueError(f"depth_ratio must be in [0, 1], got {depth_ratio}")
    if total_tokens <= 0:
        raise ValueError(f"total_tokens must be positive, got {total_tokens}")

    filler_tokens = tokenize(filler_text)
    needle_tokens = tokenize(needle)
    if not filler_tokens:
        raise ValueError("filler_text produced no tokens")

    # Repeat filler until long enough to fill the haystack body.
    body_len = max(total_tokens - len(needle_tokens), 0)
    while len(filler_tokens) < body_len:
        filler_tokens = filler_tokens + filler_tokens
    filler_tokens = filler_tokens[:body_len]

    insert_at = min(int(body_len * depth_ratio), body_len)
    haystack = filler_tokens[:insert_at] + needle_tokens + filler_tokens[insert_at:]
    return " ".join(haystack)


def score_niah(model, haystack, question, expected):
    answer = model.complete(f"Context: {haystack}\nQ: {question}\nA:", max_tokens=50)
    return 1 if expected.lower() in answer.lower() else 0
```

Quét `depth_ratio` ∈ {0, 0.25, 0.5, 0.75, 1.0} × `total_tokens` ∈ {1k, 4k, 16k, 64k}. Vẽ heatmap. Đó chính là "tấm thẻ điểm" NIAH cho model mục tiêu của bạn.

### Bước 2: biến thể multi-needle

```python
def build_multi_needle(filler, needles, total_tokens):
    depths = [0.1, 0.4, 0.7]
    chunks = [filler[:int(total_tokens * 0.1)]]
    for depth, needle in zip(depths, needles):
        chunks.append(needle)
        next_chunk = filler[int(total_tokens * depth): int(total_tokens * (depth + 0.3))]
        chunks.append(next_chunk)
    return " ".join(chunks)
```

Các câu hỏi kiểu "Ba từ khóa bí mật là gì?" đòi hỏi phải truy xuất được cả ba. Thành công ở single-needle không hề dự đoán được thành công ở multi-needle.

### Bước 3: multi-hop variable tracing (kiểu RULER)

```python
haystack = """X1 = 42. ... (filler) ... X2 = X1 + 10. ... (filler) ... X3 = X2 * 2."""
question = "What is X3?"
```

Câu trả lời đòi hỏi phải nối chuỗi ba phép gán liên tiếp. Các model frontier ở mức 128k thường rớt xuống chỉ còn 50-70% độ chính xác ở bài này.

### Bước 4: chạy LongBench v2 trên stack của bạn

```python
from datasets import load_dataset
longbench = load_dataset("THUDM/LongBench-v2")

def eval_model_on_longbench(model, subset="single-doc-qa"):
    tasks = [x for x in longbench["test"] if x["task"] == subset]
    correct = 0
    for x in tasks:
        answer = model.complete(x["context"] + "\n\nQ: " + x["question"], max_tokens=20)
        if normalize(answer) == normalize(x["answer"]):
            correct += 1
    return correct / len(tasks)
```

Báo cáo độ chính xác theo từng nhóm (per-category). Điểm số tổng hợp (aggregate) sẽ che giấu mất những khác biệt lớn ở cấp độ từng task.

## Cạm Bẫy

- **Chỉ đánh giá bằng NIAH.** Vượt qua NIAH ở mức 1M token không nói lên được điều gì về khả năng multi-hop. Luôn chạy thêm RULER hoặc một bài test multi-hop tùy chỉnh.
- **Lấy mẫu depth không đa dạng.** Nhiều cách triển khai chỉ test ở depth=0.5. Hãy test ở depth = 0, 0.25, 0.5, 0.75, 1.0, hiệu ứng "lost in the middle" (lạc mất ở giữa) là có thật.
- **Trùng lặp từ vựng với filler.** Nếu needle chia sẻ từ khóa với phần filler, việc truy xuất trở nên quá dễ dàng, không còn ý nghĩa kiểm thử. Hãy dùng các needle không trùng lặp kiểu NoLiMa.
- **Bỏ qua độ trễ (latency).** Prompt 1M token cần 30-120 giây để prefill. Hãy đo time-to-first-token song song với độ chính xác.
- **Tin vào con số do vendor tự công bố.** OpenAI, Google, Anthropic đều tự công bố điểm số riêng của mình. Luôn tự chạy lại độc lập trên use case của bạn.

## Ứng Dụng

Bộ công cụ năm 2026:

| Tình huống | Benchmark |
|-----------|-----------|
| Kiểm tra nhanh (sanity check) | Custom NIAH ở 3 mức depth × 3 độ dài |
| Chọn model cho production | RULER (13 task) ở độ dài mục tiêu của bạn |
| Chất lượng QA trong tình huống thực tế | Subset single-doc-QA của LongBench v2 |
| Suy luận multi-hop | BABILong hoặc variable-tracing tùy chỉnh |
| Hội thoại / đối thoại | MRCR 8-needle ở độ dài mục tiêu của bạn |
| Regression khi nâng cấp model | Harness NIAH + RULER cố định trong nội bộ, chạy trên mọi model mới |

Nguyên tắc kinh nghiệm cho production: đừng bao giờ tin vào context window nếu bạn chưa chạy NIAH kèm ít nhất 1 task reasoning ở đúng độ dài dự định sử dụng.

## Đóng Gói

Lưu thành `outputs/skill-long-context-eval.md`:

```markdown
---
name: long-context-eval
description: Design a long-context evaluation battery for a given model and use case.
version: 1.0.0
phase: 5
lesson: 28
tags: [nlp, long-context, evaluation]
---

Given a target model, target context length, and use case, output:

1. Tests. NIAH depth × length grid; RULER multi-hop; custom domain task.
2. Sampling. Depths 0, 0.25, 0.5, 0.75, 1.0 at each length.
3. Metrics. Retrieval pass rate; reasoning pass rate; time-to-first-token; cost-per-query.
4. Cutoff. Effective retrieval length (90% pass) and effective reasoning length (70% pass). Report both.
5. Regression. Fixed harness, rerun on every model upgrade, surface deltas.

Refuse to trust a context window from the model card alone. Refuse NIAH-only evaluation for any multi-hop workload. Refuse vendor self-reported long-context scores as independent evidence.
```

## Bài Tập

1. **Dễ.** Xây một bài NIAH với 3 mức depth (0.25, 0.5, 0.75) × 3 độ dài (1k, 4k, 16k). Chạy trên một model bất kỳ. Vẽ pass rate thành heatmap 3×3.
2. **Trung bình.** Thêm biến thể 3-needle. Đo khả năng truy xuất đủ cả 3 needle ở mỗi độ dài. So sánh với pass rate của single-needle tại cùng độ dài.
3. **Khó.** Xây dựng một task variable-tracing (X1 → X2 → X3, với 3 bước hop) nhúng trong 64k filler. Đo độ chính xác trên 3 model frontier. Báo cáo độ dài reasoning thực dụng (effective reasoning length) cho từng model.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| NIAH | Needle in haystack | Gài một fact vào phần filler, yêu cầu model truy xuất lại. |
| RULER | NIAH phiên bản nâng cấp | 13 loại task trải trên retrieval / multi-hop / aggregation / QA. |
| Effective context | Dung lượng thực sự | Độ dài mà tại đó độ chính xác vẫn còn giữ trên ngưỡng. |
| Lost in the middle | Thiên lệch theo depth | Model chú ý kém hơn tới nội dung nằm ở giữa các input dài. |
| Multi-needle | Nhiều fact cùng lúc | Nhiều needle được gài; kiểm tra khả năng "tung hứng" attention, chứ không chỉ retrieval đơn thuần. |
| MRCR | Multi-round coref | Phân giải đồng tham chiếu với 8, 24, hoặc 100 needle; bộc lộ hiện tượng attention bị bão hòa. |
| NoLiMa | Non-lexical needle | Needle và câu hỏi không chia sẻ token nào trên bề mặt; đòi hỏi phải suy luận. |

## Đọc Thêm

- [Kamradt (2023). Needle in a Haystack analysis](https://github.com/gkamradt/LLMTest_NeedleInAHaystack) — repo NIAH nguyên bản.
- [Hsieh et al. (2024). RULER: What's the Real Context Size of Your Long-Context LMs?](https://arxiv.org/abs/2404.06654) — benchmark đa task.
- [Bai et al. (2024). LongBench v2](https://arxiv.org/abs/2412.15204) — đánh giá long-context trong tình huống thực tế.
- [Modarressi et al. (2024). NoLiMa: Non-lexical needles](https://arxiv.org/abs/2404.06666) — các needle khó hơn.
- [Kuratov et al. (2024). BABILong](https://arxiv.org/abs/2406.10149) — suy luận trong haystack.
- [Liu et al. (2024). Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) — bài báo về thiên lệch depth.
