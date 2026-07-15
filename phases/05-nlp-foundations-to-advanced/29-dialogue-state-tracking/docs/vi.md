# Dialogue State Tracking

> "Tôi muốn một nhà hàng giá rẻ ở phía bắc... à không, đổi thành tầm trung... và thêm món Italian." Ba lượt hội thoại, ba lần cập nhật state. DST giữ cho dict slot-value luôn đồng bộ để việc đặt chỗ diễn ra suôn sẻ.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần trước:** Phase 5 · 17 (Chatbots), Phase 5 · 20 (Structured Outputs)
**Thời gian:** ~75 phút

## Vấn Đề

Trong một hệ thống dialogue hướng tác vụ (task-oriented), mục tiêu của user được mã hóa thành một tập các cặp slot-value: `{cuisine: italian, area: north, price: moderate}`. Mỗi lượt nói của user có thể thêm, thay đổi, hoặc xóa một slot. Hệ thống phải đọc toàn bộ đoạn hội thoại và xuất ra state hiện tại một cách chính xác.

Chỉ cần sai một slot thôi là hệ thống sẽ đặt nhầm nhà hàng, đặt nhầm chuyến bay, hoặc tính tiền nhầm thẻ. DST chính là bản lề nối giữa điều user nói và điều backend thực thi.

Tại sao DST vẫn quan trọng vào năm 2026 dù đã có LLM:

- Các domain nhạy cảm về tuân thủ (compliance) như banking, healthcare, đặt vé máy bay đòi hỏi slot value phải xác định (deterministic), không phải sinh ra tự do (free-form generation).
- Các agent dùng tool (tool-use agents) vẫn cần resolve slot trước khi gọi API.
- Việc sửa lỗi qua nhiều lượt (multi-turn correction) khó hơn ta tưởng: "à không, đổi thành thứ Năm nhé."

Pipeline hiện đại: kết hợp các khái niệm DST cổ điển + LLM extractor + guardrail structured-output.

## Khái Niệm

![DST: dialog history → slot-value state](../assets/dst.svg)

**Cấu trúc task.** Một schema định nghĩa các domain (restaurant, hotel, taxi) và các slot của chúng (cuisine, area, price, people). Mỗi slot có thể để trống, được điền một giá trị từ một tập đóng (price: {cheap, moderate, expensive}), hoặc một giá trị tự do (name: "The Copper Kettle").

**Hai cách hình thức hóa DST.**

- **Classification.** Với mỗi cặp (slot, candidate_value), dự đoán yes/no. Phù hợp cho các slot có từ vựng đóng (closed-vocab). Là chuẩn phổ biến trước năm 2020.
- **Generation.** Cho trước đoạn hội thoại, sinh ra slot value dưới dạng văn bản tự do. Phù hợp cho các slot có từ vựng mở (open-vocab). Là mặc định hiện đại.

**Metric.** Joint Goal Accuracy (JGA) — tỷ lệ các lượt mà *toàn bộ* slot đều đúng. Kiểu tất cả hoặc không gì cả (all-or-nothing). Bảng xếp hạng MultiWOZ 2.4 dẫn đầu quanh mức 83% vào năm 2026.

**Kiến trúc.**

1. **Rule-based (regex + keyword theo slot).** Baseline mạnh cho các domain hẹp. Dễ debug.
2. **TripPy / BERT-DST.** Generation dựa trên copy với BERT encoding. Là chuẩn thời trước-LLM.
3. **LDST (LLaMA + LoRA).** LLM được instruction-tune với prompting theo domain-slot. Đạt chất lượng ngang ChatGPT trên MultiWOZ 2.4.
4. **Ontology-free (2024-26).** Bỏ qua schema; sinh trực tiếp cả tên slot lẫn giá trị. Xử lý được các domain mở.
5. **Prompt + structured output (2024-26).** LLM với Pydantic schema + constrained decoding. 5 dòng code, sẵn sàng production.

### Các Kiểu Lỗi Kinh Điển

- **Co-reference giữa các lượt.** "Cứ giữ lựa chọn đầu tiên nhé." Cần resolve xem là lựa chọn nào.
- **Ghi đè (over-write) vs nối thêm (append).** User nói "thêm món Italian." Bạn thay thế cuisine hay nối thêm?
- **Xác nhận ngầm (implicit confirmations).** "Ok được đó" — điều đó có nghĩa là chấp nhận booking được đề xuất không?
- **Correction.** "À thôi đổi thành 7 giờ tối." Phải cập nhật time mà không xóa các slot khác.
- **Coreference tới câu nói trước đó của system.** "Ừ, cái đó." "Cái đó" là cái nào?

## Xây Dựng

### Bước 1: Rule-Based Slot Extractor

Xem `code/main.py`. Regex + từ điển đồng nghĩa (synonym dictionaries) bao phủ 70% các câu nói chuẩn (canonical utterances) trong các domain hẹp:

```python
CUISINE_SYNONYMS = {
    "italian": ["italian", "pasta", "pizza", "italy"],
    "chinese": ["chinese", "chow mein", "noodles"],
}


def extract_cuisine(utterance):
    for canonical, synonyms in CUISINE_SYNONYMS.items():
        if any(syn in utterance.lower() for syn in synonyms):
            return canonical
    return None
```

Dễ vỡ (brittle) ngoài phạm vi từ vựng chuẩn. Hoạt động tốt cho các xác nhận slot mang tính xác định.

### Bước 2: Vòng Lặp Cập Nhật State

```python
def update_state(state, utterance):
    new_state = dict(state)
    for slot, extractor in SLOT_EXTRACTORS.items():
        value = extractor(utterance)
        if value is not None:
            new_state[slot] = value
    for slot in NEGATION_CLEARS:
        if is_negated(utterance, slot):
            new_state[slot] = None
    return new_state
```

Ba bất biến (invariant) cần giữ:

- Không bao giờ reset một slot mà user chưa hề động tới.
- Phủ định tường minh ("thôi bỏ qua chuyện cuisine đi") phải xóa slot.
- Correction từ user ("à mà...") phải ghi đè, không phải nối thêm.

### Bước 3: DST Dẫn Dắt Bởi LLM Với Structured Output

```python
from pydantic import BaseModel
from typing import Literal, Optional
import instructor

class RestaurantState(BaseModel):
    cuisine: Optional[Literal["italian", "chinese", "indian", "thai", "any"]] = None
    area: Optional[Literal["north", "south", "east", "west", "center"]] = None
    price: Optional[Literal["cheap", "moderate", "expensive"]] = None
    people: Optional[int] = None
    day: Optional[str] = None


def llm_dst(history, llm):
    prompt = f"""You track the slot values of a restaurant booking across turns.
Dialogue so far:
{render(history)}

Update the state based on the latest user turn. Output only the JSON state."""
    return llm(prompt, response_model=RestaurantState)
```

Instructor + Pydantic đảm bảo luôn có một state object hợp lệ. Không cần regex, không lệch schema, không có slot bị hallucinate.

### Bước 4: Đánh Giá JGA

```python
def joint_goal_accuracy(predicted_states, gold_states):
    correct = sum(1 for p, g in zip(predicted_states, gold_states) if p == g)
    return correct / len(predicted_states)
```

Hiệu chỉnh (calibrate): tỷ lệ các lượt mà hệ thống đúng TẤT CẢ slot là bao nhiêu? Với MultiWOZ 2.4, các hệ thống top năm 2026: 80-83%. Hệ thống in-domain của bạn nên vượt qua mức đó trên tập từ vựng hẹp của mình, nếu không thì LLM baseline sẽ đánh bại bạn.

### Bước 5: Xử Lý Correction

```python
CORRECTION_CUES = {"actually", "no wait", "on second thought", "change that to"}


def is_correction(utterance):
    return any(cue in utterance.lower() for cue in CORRECTION_CUES)
```

Khi phát hiện một correction, hãy ghi đè slot vừa được cập nhật gần nhất thay vì nối thêm. Khó làm đúng nếu không có sự trợ giúp của LLM. Pattern hiện đại: luôn để LLM sinh lại toàn bộ state từ lịch sử hội thoại thay vì cập nhật tăng dần (incrementally) — cách này tự nhiên xử lý được correction.

## Cạm Bẫy

- **Chi phí sinh lại toàn bộ lịch sử (full-history regeneration).** Để LLM sinh lại state ở mỗi lượt sẽ tốn tổng số token theo O(n²). Giới hạn (cap) lịch sử hoặc tóm tắt các lượt cũ hơn.
- **Trôi schema (schema drift).** Thêm slot mới sau này sẽ phá vỡ dữ liệu training cũ. Hãy version hóa schema của bạn.
- **Nhạy chữ hoa/thường (case sensitivity).** "Italian" so với "italian" so với "ITALIAN" — cần chuẩn hóa (normalize) ở mọi nơi.
- **Kế thừa ngầm (implicit inheritance).** Nếu user đã từng chỉ định "cho 4 người," một yêu cầu mới về giờ giấc khác không nên xóa slot people. Luôn truyền toàn bộ lịch sử.
- **Free-form vs closed-set.** Tên, giờ giấc, và địa chỉ cần slot dạng tự do; cuisine và area thì đóng. Hãy kết hợp cả hai trong schema.

## Ứng Dụng

Stack năm 2026:

| Tình huống | Cách tiếp cận |
|-----------|----------|
| Domain hẹp (một hoặc hai intent) | Rule-based + regex |
| Domain rộng, có dữ liệu đã gán nhãn | LDST (LLaMA + LoRA trên dữ liệu kiểu MultiWOZ) |
| Domain rộng, không có nhãn, sẵn sàng production | LLM + Instructor + Pydantic schema |
| Giọng nói / voice | ASR + normalizer + LLM-DST |
| Luồng đặt chỗ đa domain | LLM dẫn dắt bởi schema với Pydantic model riêng cho từng domain |
| Nhạy cảm về tuân thủ (compliance) | Rule-based làm chính, LLM là fallback với luồng xác nhận |

## Triển Khai

Lưu thành `outputs/skill-dst-designer.md`:

```markdown
---
name: dst-designer
description: Design a dialogue state tracker — schema, extractor, update policy, evaluation.
version: 1.0.0
phase: 5
lesson: 29
tags: [nlp, dialogue, task-oriented]
---

Given a use case (domain, languages, vocab openness, compliance needs), output:

1. Schema. Domain list, slots per domain, open vs closed vocabulary per slot.
2. Extractor. Rule-based / seq2seq / LLM-with-Pydantic. Reason.
3. Update policy. Regenerate-whole-state / incremental; correction handling; negation handling.
4. Evaluation. Joint Goal Accuracy on a held-out dialogue set, slot-level precision/recall, confusion on the hardest slot.
5. Confirmation flow. When to explicitly ask the user to confirm (destructive actions, low-confidence extractions).

Refuse LLM-only DST for compliance-sensitive slots without a rule-based secondary check. Refuse any DST that cannot roll back a slot on user correction. Flag schemas without version tags.
```

## Bài Tập

1. **Dễ.** Xây dựng bộ theo dõi state rule-based trong `code/main.py` cho 3 slot (cuisine, area, price). Kiểm thử trên 10 đoạn hội thoại tự tạo tay. Đo JGA.
2. **Trung bình.** Cùng bộ dữ liệu đó nhưng dùng Instructor + Pydantic + một LLM nhỏ. So sánh JGA. Xem xét kỹ các lượt hội thoại khó nhất.
3. **Khó.** Triển khai cả hai cách và định tuyến (route): rule-based làm chính, fallback sang LLM khi rule-based chỉ xuất ra ít hơn 2 slot với độ tự tin thấp. Đo JGA tổng hợp và chi phí inference trên mỗi lượt.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| DST | Dialogue state tracking | Duy trì dict slot-value xuyên suốt các lượt hội thoại. |
| Slot | Đơn vị của ý định user | Tham số có tên mà backend cần (cuisine, date). |
| Domain | Khu vực tác vụ | Restaurant, hotel, taxi, mỗi cái là một tập slot. |
| JGA | Joint Goal Accuracy | Tỷ lệ các lượt mà mọi slot đều đúng. All-or-nothing. |
| MultiWOZ | Benchmark chuẩn | Bộ dữ liệu Multi-domain WOZ; chuẩn đánh giá DST. |
| Ontology-free DST | Không có schema | Sinh trực tiếp tên slot và giá trị, không có danh sách cố định. |
| Correction | "À mà..." | Lượt hội thoại ghi đè lên một slot đã được điền trước đó. |

## Đọc Thêm

- [Budzianowski et al. (2018). MultiWOZ — A Large-Scale Multi-Domain Wizard-of-Oz](https://arxiv.org/abs/1810.00278) — benchmark kinh điển.
- [Feng et al. (2023). Towards LLM-driven Dialogue State Tracking (LDST)](https://arxiv.org/abs/2310.14970) — instruction tuning LLaMA + LoRA cho DST.
- [Heck et al. (2020). TripPy — A Triple Copy Strategy for Value Independent Neural Dialog State Tracking](https://arxiv.org/abs/2005.02877) — công cụ chủ lực DST dựa trên copy.
- [King, Flanigan (2024). Unsupervised End-to-End Task-Oriented Dialogue with LLMs](https://arxiv.org/abs/2404.10753) — TOD không giám sát dựa trên EM.
- [MultiWOZ leaderboard](https://github.com/budzianowski/multiwoz) — kết quả DST chuẩn.
