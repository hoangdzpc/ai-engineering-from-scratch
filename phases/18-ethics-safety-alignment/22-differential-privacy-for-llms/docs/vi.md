# Differential Privacy cho LLM

> DP-SGD vẫn là chuẩn mực, cập nhật gradient có thêm nhiễu để cung cấp bảo đảm hình thức (epsilon, delta). Chi phí phát sinh về compute, memory và utility là đáng kể, DP fine-tuning tiết kiệm tham số (LoRA + DP-SGD) là cấu hình phổ biến năm 2025 (ACM 2025). Hai luồng bằng chứng đang mâu thuẫn nhau: membership inference dựa trên canary (Duan et al., 2024) báo cáo thành công hạn chế khi tấn công language model; trích xuất dữ liệu huấn luyện (training-data extraction) (Carlini et al., 2021; Nasr et al., 2025) lại phục hồi được lượng lớn nội dung ghi nhớ y nguyên (verbatim memorization). Cách giải quyết (arXiv:2503.06808, tháng 3/2025): khoảng cách nằm ở việc đo lường cái gì, canary được chèn vào so với dữ liệu "dễ trích xuất nhất". Các thiết kế canary mới cho phép loss-based MIA mà không cần shadow model, và tạo ra lần audit DP đầu tiên có ý nghĩa cho một LLM huấn luyện trên dữ liệu thật với bảo đảm DP thực tế. Các phương án thay thế: PMixED (arXiv:2403.15638), private prediction tại thời điểm inference thông qua mixture of experts trên phân phối next-token; DP synthetic data generation (Google Research 2024). Kiểu tấn công mới nổi: Differential Privacy Reversal via LLM Feedback, rò rỉ qua confidence score.

**Loại:** Xây dựng
**Ngôn ngữ:** Python (stdlib, minh họa DP-SGD noise-injection và bộ đếm ε-δ)
**Kiến thức cần trước:** Phase 01 · 09 (lý thuyết thông tin), Phase 10 · 01 (huấn luyện mô hình lớn)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Định nghĩa (epsilon, delta)-differential privacy và nêu công thức DP-SGD.
- Giải thích mâu thuẫn giai đoạn 2024-2025: canary MIA và training-data extraction cho ra hai bức tranh khác nhau.
- Mô tả PMixED và lý do tại sao private prediction tại thời điểm inference là phương án thay thế cho DP training.
- Mô tả kiểu tấn công Differential Privacy Reversal via LLM Feedback.

## Vấn đề

LLM ghi nhớ. Carlini et al. 2021 cho thấy các language model production tái tạo lại y nguyên văn bản huấn luyện khi được yêu cầu. DP là biện pháp phòng vệ hình thức: huấn luyện sao cho đầu ra chứng minh được là không nhạy cảm với bất kỳ một mẫu huấn luyện đơn lẻ nào. Bằng chứng giai đoạn 2024-2025 cho thấy DP-SGD là cần thiết, nhưng các giá trị ε được triển khai trên thực tế có thể không khớp với threat model.

## Khái niệm

### (ε, δ)-differential privacy

Một thuật toán ngẫu nhiên M là (ε, δ)-DP nếu với bất kỳ hai tập dữ liệu chỉ khác nhau ở một mẫu, và bất kỳ sự kiện S nào:
P(M(D) thuộc S) <= e^ε * P(M(D') thuộc S) + δ.

Diễn giải: phân phối đầu ra đủ gần nhau (được tham số hóa bởi ε) sao cho không thể suy luận đáng tin cậy về đóng góp của một cá nhân đơn lẻ, ngoại trừ với xác suất δ.

### DP-SGD

Abadi et al. 2016. Công thức chuẩn:
1. Lấy mẫu một mini-batch.
2. Tính gradient cho từng mẫu (per-example gradient).
3. Clip từng per-example gradient về một ngưỡng C.
4. Cộng tổng các gradient đã clip và thêm nhiễu Gaussian với độ lệch chuẩn σ * C.
5. Dùng tổng đã nhiễu hóa để cập nhật tham số.

Chi phí privacy được theo dõi bởi một accountant (Moments Accountant, Rényi DP accountant). Các giá trị ε được báo cáo trong tài liệu về LLM biến thiên rất nhiều tùy theo threat model, độ nhạy cảm của dữ liệu và mục tiêu utility, không có một giá trị ε mặc định "an toàn" phổ quát nào cả. Một số ví dụ đã công bố nằm trong khoảng ε ≈ 1-10 ở một số cấu hình huấn luyện LLM, nhưng đây chỉ là minh họa, không phải giá trị mặc định được khuyến nghị. ε càng thấp thường đòi hỏi nhiễu càng nhiều và có thể làm tăng tổn thất utility.

### LoRA + DP-SGD

DP-SGD đầy đủ trên một frontier model là bất khả thi về chi phí. LoRA (Hu et al. 2022) giới hạn việc cập nhật gradient chỉ trong một adapter nhỏ, giảm bớt lượng lưu trữ per-example gradient. LoRA + DP-SGD là cấu hình phổ biến năm 2025. Bảo đảm DP áp dụng cho adapter, còn base model được giữ cố định.

### Mâu thuẫn giai đoạn 2024-2025

Hai luồng bằng chứng:

- **Canary MIA (Duan et al. 2024).** Chèn các canary độc nhất vào dữ liệu huấn luyện, đo xem một kẻ tấn công membership-inference có thể nhận diện chúng hay không. Báo cáo thành công hạn chế trên language model. Gợi ý rằng MIA là khó.
- **Training-data extraction (Carlini 2021, Nasr et al. 2025).** Prompt mô hình bằng một prefix, đo xem nó có phục hồi được văn bản y nguyên từ dữ liệu huấn luyện hay không. Báo cáo mức độ ghi nhớ đáng kể. Gợi ý rằng MIA lại dễ theo nghĩa có liên quan.

Cách giải quyết tháng 3/2025 (arXiv:2503.06808): hai cách tiếp cận này đo lường hai thứ khác nhau. MIA hỏi "mẫu e có nằm trong D hay không?" trên các canary được chèn vào. Extraction hỏi "tôi có thể phục hồi được gì từ D?" Mẫu "dễ trích xuất nhất" mới là thứ quan trọng đối với privacy, canary báo cáo thấp hơn thực tế vì chúng không được tối ưu hóa để dễ trích xuất.

Các thiết kế canary mới. Loss-based MIA không cần shadow model. Lần audit DP đầu tiên có ý nghĩa cho một LLM trên dữ liệu thật với bảo đảm DP thực tế.

### Các phương án thay thế cho DP training

- **PMixED (arXiv:2403.15638).** Private prediction tại thời điểm inference. Mixture of experts trên phân phối next-token, mỗi expert chỉ thấy một phần (shard) dữ liệu huấn luyện, bước tổng hợp (aggregation) thêm nhiễu để đạt DP. Tránh hoàn toàn việc phải DP training.
- **DP synthetic data generation (Google Research 2024).** LoRA fine-tune với DP-SGD, lấy mẫu dữ liệu tổng hợp (synthetic data), huấn luyện một classifier downstream trên dữ liệu tổng hợp đó.

Cả hai đều né tránh chi phí utility của việc DP training đầy đủ, đổi lại là một threat model khác.

### Differential Privacy Reversal via LLM Feedback

Kiểu tấn công mới nổi năm 2025. Dùng confidence score của một mô hình đã DP-trained làm oracle để tái nhận diện cá nhân. Ngay cả khi đầu ra không rò rỉ, phân phối confidence vẫn có thể rò rỉ.

Cách phòng vệ: không để lộ confidence, hoặc truncate/quantize chúng trước khi để lộ. Đây là một yêu cầu bổ sung nằm ngoài phạm vi của (ε, δ)-DP training.

### Vị trí bài học này trong Phase 18

Bài 20-21 nói về bias/fairness. Bài 22 nói về privacy. Bài 23 nói về provenance thông qua watermarking. Bài 27 bao quát tầng data-provenance về mặt quy định pháp lý (regulatory).

## Thực hành

`code/main.py` mô phỏng DP-SGD trên một bộ dữ liệu binary-classification đơn giản. Bạn có thể sweep noise multiplier σ và clipping norm C, đồng thời theo dõi ngân sách (ε, δ) và chi phí về accuracy. Một "canary attack" chèn một mẫu huấn luyện độc nhất và đo xem một log-loss test có phát hiện được nó hay không, trước và sau khi áp dụng DP.

## Triển khai

Bài học này tạo ra `outputs/skill-dp-audit.md`. Cho một tuyên bố DP trên một deployment language model, nó audit: các giá trị (ε, δ), accountant được sử dụng, quy trình đánh giá MIA, và liệu các vector rò rỉ qua confidence-exposure đã được đánh giá hay chưa.

## Bài tập

1. Chạy `code/main.py`. Sweep σ trong {0.5, 1.0, 2.0} và báo cáo đánh đổi (ε, δ)-accuracy. Xác định điểm mà tại đó utility sụp đổ.

2. Cài đặt một canary insertion và một log-loss test. Đo tỷ lệ phát hiện trước và sau DP-SGD tại σ = 1.0.

3. Đọc Nasr et al. 2025 về training-data extraction. Vì sao thành công của extraction không sụp đổ ở mức ε vừa phải? Điều này ngụ ý gì về việc dùng MIA làm phương pháp đánh giá?

4. Thiết kế một deployment dùng PMixED (arXiv:2403.15638) hoạt động hoàn toàn tại thời điểm inference. Threat model mà PMixED giải quyết được nhưng DP-SGD thì không, là gì?

5. Phác thảo kiểu tấn công DP Reversal via LLM Feedback. Thiết kế một biện pháp đối phó để hạn chế rò rỉ qua confidence score và ước tính chi phí triển khai của nó.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| DP | "(ε, δ)-differential privacy" | Privacy hình thức: phân phối đầu ra gần nhau khi tập dữ liệu lân cận thay đổi |
| DP-SGD | "SGD có thêm nhiễu" | Clip gradient + thêm nhiễu Gaussian, phương pháp DP training chuẩn |
| LoRA + DP-SGD | "fine-tune riêng tư hiệu quả" | DP-SGD trên các adapter low-rank, cấu hình chuẩn năm 2025 |
| MIA | "membership inference" | Kiểu tấn công xác định xem một mẫu có nằm trong dữ liệu huấn luyện hay không |
| Canary | "mẫu watermark được chèn vào" | Mẫu huấn luyện độc nhất dùng để đo mức rò rỉ DP |
| PMixED | "mixture private inference" | DP tại thời điểm inference thông qua mixture-of-experts trên phân phối next-token |
| DP Reversal | "tấn công rò rỉ qua confidence" | Kiểu tấn công dùng confidence của mô hình làm oracle để tái nhận diện |

## Đọc thêm

- [Abadi et al., DP-SGD (arXiv:1607.00133)](https://arxiv.org/abs/1607.00133), thuật toán DP training chuẩn
- [Carlini et al., Extracting Training Data (arXiv:2012.07805)](https://arxiv.org/abs/2012.07805), bài báo kinh điển về extraction
- [Duan et al., Canary MIA on LLMs (arXiv:2402.07841, 2024)](https://arxiv.org/abs/2402.07841), MIA thành công hạn chế
- [Kowalczyk et al., Auditing DP for LLMs (arXiv:2503.06808, tháng 3/2025)](https://arxiv.org/abs/2503.06808), cách giải quyết mâu thuẫn
- [PMixED (arXiv:2403.15638)](https://arxiv.org/abs/2403.15638), private prediction tại thời điểm inference
