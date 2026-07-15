# Benchmarks: WebArena và OSWorld

> WebArena kiểm tra năng lực của web-agent trên bốn ứng dụng tự host. OSWorld kiểm tra năng lực của desktop-agent trên Ubuntu, Windows, macOS. Khi ra mắt (2023 đến 2024), cả hai đều cho thấy khoảng cách rất lớn giữa agent tốt nhất và con người. Khoảng cách này đang thu hẹp dần, nhưng các failure mode thì vẫn y nguyên.

**Loại:** Học
**Ngôn ngữ:** Python (stdlib)
**Kiến thức cần trước:** Phase 14 · 19 (SWE-bench, GAIA)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Mô tả bốn ứng dụng tự host của WebArena và lý do vì sao evaluation dựa trên execution lại quan trọng.
- Giải thích vì sao OSWorld dùng screenshot thực của hệ điều hành thay vì accessibility API.
- Nêu tên hai failure mode chính của OSWorld: GUI grounding và operational knowledge.
- Tóm tắt những gì OSWorld-G và OSWorld-Human bổ sung thêm so với benchmark gốc.

## Vấn đề

Các generalist agent có thể gọi tool. Nhưng liệu chúng có thể điều khiển browser qua 20 lần click để hoàn tất một lượt checkout mua hàng không? Liệu chúng có thể cấu hình một máy Linux chỉ bằng bàn phím và chuột không? Đây chính là những câu hỏi mà WebArena và OSWorld trả lời.

## Khái niệm

### WebArena (Zhou et al., ICLR 2024)

- 812 task dài hơi (long-horizon) trải trên bốn ứng dụng web tự host: một trang shopping, một forum, một dev tool kiểu GitLab, một CMS cho doanh nghiệp.
- Cộng thêm các tiện ích: bản đồ, máy tính, scratchpad.
- Evaluation dựa trên execution thông qua gym API, tức là kiểm tra xem đơn hàng đã được đặt chưa, issue đã được đóng chưa, trang CMS đã được cập nhật chưa.
- Tại thời điểm ra mắt: agent GPT-4 tốt nhất đạt tỷ lệ thành công 14.41% so với 78.24% của con người.

Việc tự host là điểm mấu chốt, benchmark không bị "chập chờn" (flaky) vì các ứng dụng mục tiêu được pin phiên bản và có thể tái lập.

### Các phần mở rộng

- **VisualWebArena** — các task được visually grounded, thành công phụ thuộc vào việc diễn giải hình ảnh (screenshot được coi là observation hạng nhất).
- **TheAgentCompany** (tháng 12/2024) — bổ sung terminal + coding, giống một môi trường làm việc từ xa thực tế hơn.

### OSWorld (Xie et al., NeurIPS 2024)

- 369 task máy tính thực tế trải trên Ubuntu, Windows, macOS.
- Điều khiển bàn phím và chuột tự do trên các ứng dụng thật.
- Screenshot 1920x1080 làm observation.
- Tại thời điểm ra mắt: model tốt nhất đạt 12.24% so với 72.36% của con người.

### Các failure mode chính

1. **GUI grounding.** Ánh xạ pixel sang element. Các model gặp khó khăn trong việc xác định vị trí UI element một cách đáng tin cậy trên độ phân giải 1920x1080.
2. **Operational knowledge.** Setting nằm ở menu nào, phím tắt nào, preference pane nào. Đây là phần đuôi kiến thức (knowledge tail) mà con người tích lũy qua nhiều năm.

### Các nghiên cứu tiếp nối

- **OSWorld-G** — bộ grounding gồm 564 mẫu cộng với training set Jedi. Tách grounding ra khỏi planning để có thể đo lường riêng từng phần.
- **OSWorld-Human** — các gold action trajectory được tuyển chọn thủ công. Cho thấy các agent hàng đầu dùng nhiều hơn 1.4-2.7 lần số bước cần thiết (khoảng cách hiệu quả trajectory, hay trajectory-efficiency gap).

### Vì sao điều này quan trọng

Claude computer use, OpenAI CUA, Gemini 2.5 Computer Use (Bài 21) đều được huấn luyện trên các workload được định hình bởi WebArena và OSWorld. Các benchmark chính là mục tiêu, còn các production model chính là câu trả lời đã được đưa ra sản phẩm.

### Những sai lầm thường gặp khi benchmark

- **Eval chỉ dựa trên screenshot.** OSWorld vận hành dựa trên screenshot, nếu đánh giá một agent dùng DOM hoặc accessibility API trên OSWorld thì sẽ bỏ lỡ toàn bộ thử thách về grounding.
- **Bỏ qua độ dài trajectory.** Chỉ chấm điểm success-rate sẽ bỏ lỡ mức kém hiệu quả 1.4-2.7 lần về số bước mà OSWorld-Human đã chỉ ra.
- **Ứng dụng tự host bị lỗi thời.** Các ứng dụng của WebArena được pin ở phiên bản cụ thể, nếu cập nhật mà không tuyển chọn (re-curation) lại thì sẽ phá vỡ khả năng so sánh.

## Thực hành xây dựng

`code/main.py` cài đặt một harness web-agent thu nhỏ (toy):

- Một state machine "shopping app" tối giản: list_items, add_to_cart, checkout.
- Gold trajectory cho 3 task.
- Một scripted agent thử thực hiện từng task.
- Evaluator dựa trên execution (kiểm tra state) và metric về hiệu quả trajectory (số bước so với gold).

Chạy nó:

```
python3 code/main.py
```

Kết quả đầu ra: tỷ lệ thành công theo từng task và hiệu quả trajectory, phản ánh đúng phương pháp luận của OSWorld-Human.

## Ứng dụng thực tế

- **WebArena Verified** được tự host trên một cluster nội bộ để evaluation liên tục.
- **OSWorld** chạy trên một dàn VM cho desktop agent.
- **Computer-use agent** (Bài 21) — Claude, OpenAI CUA, Gemini, tất cả đều được huấn luyện trên các workload tương tự.
- **Các luồng sản phẩm của riêng bạn** — thu thập gold trajectory cho 20 task quan trọng nhất, rồi chạy agent để kiểm thử hàng tuần.

## Đưa vào sản phẩm

`outputs/skill-web-desktop-harness.md` xây dựng một harness cho web/desktop agent với eval dựa trên execution và metric hiệu quả trajectory.

## Bài tập

1. Mở rộng harness thu nhỏ với một ứng dụng thứ hai (một forum). Viết 3 task cùng gold trajectory.
2. Thêm báo cáo hiệu quả trajectory cho từng task. Trên bản toy của bạn, agent đang tốn gấp 1x, 2x, hay 3x so với gold?
3. Cài đặt một tool "gây nhiễu" (distractor), một tool mà gold trajectory không bao giờ dùng đến. Liệu scripted agent có bị "cám dỗ" sử dụng nó không?
4. Đọc OSWorld-G. Bạn sẽ tách các lỗi grounding khỏi các lỗi planning trong bộ eval của riêng mình như thế nào?
5. Đọc README của các ứng dụng WebArena. Điều gì sẽ hỏng khi bạn nâng cấp một trong các phiên bản ứng dụng đã bị pin?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| WebArena | "Benchmark cho web agent" | 812 task trải trên 4 ứng dụng tự host; evaluation kiểu gym |
| VisualWebArena | "Visual WebArena" | WebArena được visually grounded; screenshot là observation |
| OSWorld | "Benchmark cho desktop agent" | 369 task trên Ubuntu/Windows/macOS thực |
| GUI grounding | "Ánh xạ pixel sang element" | Model xác định vị trí UI element trên độ phân giải 1920x1080 |
| Operational knowledge | "Hiểu biết vận hành hệ điều hành" | Menu nào, phím tắt nào, preference pane nào |
| OSWorld-G | "Bộ grounding" | 564 mẫu chỉ dành cho grounding cộng với training set |
| OSWorld-Human | "Gold trajectory" | Chuỗi hành động chuyên gia thủ công để đo hiệu quả |
| Trajectory efficiency | "Số bước so với gold" | Số bước của agent chia cho mức tối thiểu của con người |

## Đọc thêm

- [Zhou et al., WebArena (arXiv:2307.13854)](https://arxiv.org/abs/2307.13854) — benchmark web bốn ứng dụng
- [Xie et al., OSWorld (arXiv:2404.07972)](https://arxiv.org/abs/2404.07972) — benchmark desktop đa hệ điều hành
- [Anthropic, Introducing computer use](https://www.anthropic.com/news/3-5-models-and-computer-use) — năng lực của Claude được định hình bởi benchmark
- [OpenAI, Computer-Using Agent](https://openai.com/index/computer-using-agent/) — số liệu OSWorld và WebArena
