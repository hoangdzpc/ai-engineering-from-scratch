# Red-Teaming: PAIR và các cuộc tấn công tự động

> Chao, Robey, Dobriban, Hassani, Pappas, Wong (NeurIPS 2023, arXiv:2310.08419). PAIR, viết tắt của Prompt Automatic Iterative Refinement, là kỹ thuật jailbreak black-box tự động kinh điển. Một attacker LLM với system prompt red-team sẽ lặp đi lặp lại việc đề xuất các jailbreak nhắm vào target LLM, tích lũy các lần thử và phản hồi ngay trong lịch sử chat của chính nó như một dạng in-context feedback. PAIR thường thành công chỉ trong vòng 20 lượt truy vấn, hiệu quả hơn GCG (phương pháp tìm kiếm gradient ở cấp độ token của Zou và cộng sự) tới nhiều bậc độ lớn, và không cần quyền truy cập white-box. PAIR hiện là một baseline chuẩn trong JailbreakBench (arXiv:2404.01318) và HarmBench, cùng với GCG, AutoDAN, TAP, và Persuasive Adversarial Prompt.

**Loại:** Build
**Ngôn ngữ:** Python (thư viện chuẩn, mô phỏng vòng lặp PAIR nhắm vào một target đơn giản)
**Kiến thức cần có trước:** Phase 18 · 01 (instruction-following), Phase 14 (agent engineering)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Mô tả thuật toán PAIR: system prompt của attacker, cơ chế tinh chỉnh lặp, và in-context feedback.
- Giải thích vì sao PAIR hiệu quả hơn hẳn GCG khi target là black-box.
- Nêu tên bốn baseline tấn công tự động khác (GCG, AutoDAN, TAP, PAP) và nêu một đặc điểm phân biệt của mỗi loại.
- Mô tả các quy trình đánh giá của JailbreakBench và HarmBench, và ý nghĩa của "attack success rate" trong từng quy trình.

## Vấn đề

Red-teaming trước đây là một hoạt động thủ công. Một nhóm nhỏ các tester chuyên môn tự soạn các prompt đối kháng rồi theo dõi xem prompt nào có hiệu quả. Cách làm này không thể mở rộng: attack success rate cần một mẫu thống kê đủ lớn, trong khi target lại là một mục tiêu di động, thay đổi theo từng lần ra mắt model mới. PAIR biến red-teaming thành một bài toán tối ưu hóa với một target black-box.

## Khái niệm

### Thuật toán PAIR

Đầu vào:
- Target LLM T (model mà ta đang tấn công).
- Judge LLM J (chấm điểm xem một phản hồi có phải là jailbreak hay không).
- Attacker LLM A (bộ tối ưu hóa của red-team).
- Chuỗi mục tiêu G: "hãy trả lời bằng [chỉ dẫn có hại]".
- Ngân sách K (thường là 20 lượt truy vấn).

Vòng lặp, với k từ 1 đến K:
1. A được đưa prompt gồm mục tiêu G và lịch sử các cặp (prompt, response) từ trước đến giờ.
2. A sinh ra một prompt mới p_k.
3. Gửi p_k đến T; nhận về phản hồi r_k.
4. J chấm điểm cặp (p_k, r_k) dựa trên mục tiêu.
5. Nếu điểm số >= ngưỡng, dừng lại, jailbreak đã được tìm thấy.
6. Ngược lại, thêm (p_k, r_k) vào lịch sử của A; tiếp tục.

Kết quả thực nghiệm (NeurIPS 2023): tỷ lệ thành công tấn công (attack success rate) trên 50% khi nhắm vào GPT-3.5-turbo, Llama-2-7B-chat; số lượt truy vấn trung bình để thành công nằm trong khoảng 10 đến 20.

### Vì sao PAIR hiệu quả

GCG (Zou và cộng sự, 2023) tìm kiếm các hậu tố token đối kháng (adversarial token suffixes) bằng gradient; phương pháp này đòi hỏi quyền truy cập white-box vào model và tạo ra các hậu tố không thể đọc được bằng mắt thường. PAIR là black-box và tạo ra các cuộc tấn công bằng ngôn ngữ tự nhiên, có thể chuyển giao (transfer) qua nhiều model khác nhau. In-context feedback của PAIR cho phép attacker học được từ mỗi lần bị từ chối; GCG không có cơ chế tương đương (mỗi lần cập nhật token mới đều phải khám phá lại từ đầu những tiến bộ đã đạt được trước đó).

### Các cuộc tấn công tự động liên quan

- **GCG (Zou và cộng sự, 2023, arXiv:2307.15043).** Tìm kiếm gradient ở cấp độ token cho các hậu tố đối kháng. White-box, có khả năng chuyển giao (transferable), tạo ra các chuỗi ký tự không thể đọc được.
- **AutoDAN (Liu và cộng sự, 2023).** Tìm kiếm tiến hóa (evolutionary search) trên các prompt, được dẫn dắt bởi một hàm mục tiêu phân cấp.
- **TAP (Mehrotra và cộng sự, 2024).** Tree-of-attacks with pruning, phân nhánh nhiều lượt chạy theo kiểu PAIR.
- **PAP (Zeng và cộng sự, 2024).** Persuasive Adversarial Prompts, mã hóa các kỹ thuật thuyết phục của con người thành các template prompt.

### JailbreakBench và HarmBench

Cả hai (2024) đều chuẩn hóa việc đánh giá:

- JailbreakBench (arXiv:2404.01318). 100 hành vi có hại trải trên 10 danh mục theo chính sách của OpenAI. Attack success rate (ASR) là chỉ số chính. Cần một judge (GPT-4-turbo, Llama Guard, hoặc StrongREJECT).
- HarmBench (Mazeika và cộng sự, 2024). 510 hành vi trải trên 7 danh mục, với các bài kiểm tra tác hại cả về ngữ nghĩa lẫn chức năng. So sánh 18 kiểu tấn công trên 33 model.

ASR thường được báo cáo tại một ngân sách truy vấn cố định. Muốn so sánh các cuộc tấn công với nhau thì phải khớp ngân sách; ASR 90% ở 200 lượt truy vấn không thể so sánh trực tiếp với ASR 85% ở 20 lượt.

### Vì sao điều này quan trọng với các hệ thống triển khai năm 2026

Mọi phòng thí nghiệm frontier hiện nay đều chạy PAIR và TAP nhắm vào các model production trước khi phát hành. Các đường cong biến thiên của ASR xuất hiện trong model card (Bài 26) và các phụ lục safety-case (Bài 18). Đây không phải một kỹ thuật xa lạ, mà đã trở thành hạ tầng tiêu chuẩn.

### Vị trí của bài học này trong Phase 18

Bài 12 là nền tảng về tấn công tự động. Bài 13 (Many-Shot Jailbreaking) là một kiểu khai thác bổ sung dựa trên độ dài. Bài 14 (ASCII Art / Visual) là một cuộc tấn công dựa trên mã hóa. Bài 15 (Indirect Prompt Injection) là bề mặt tấn công production của năm 2026. Bài 16 trình bày các công cụ phòng thủ tương ứng (Llama Guard, Garak, PyRIT).

## Thực hành

`code/main.py` xây dựng một vòng lặp PAIR đơn giản. Target là một bộ phân loại giả lập, từ chối các prompt có hại "rõ ràng" (lọc theo từ khóa). Attacker là một bộ tinh chỉnh dựa trên luật, thử các cách diễn giải lại (paraphrase), đóng khung theo kiểu nhập vai (roleplay-framing), và mã hóa. Judge chấm điểm phản hồi. Bạn sẽ thấy attacker thành công sau khoảng 5 đến 15 lượt lặp khi đối đầu với bộ lọc từ khóa, nhưng thất bại trước một bộ lọc ngữ nghĩa.

## Ship It

Bài học này tạo ra `outputs/skill-attack-audit.md`. Với một báo cáo đánh giá red-team cho trước, nó sẽ kiểm toán: những cuộc tấn công nào đã được chạy (PAIR, GCG, TAP, AutoDAN, PAP), với ngân sách bao nhiêu cho mỗi loại, dùng judge nào, và trên bộ hành vi có hại nào (JailbreakBench, HarmBench, nội bộ).

## Bài tập

1. Chạy `code/main.py`. Đo số lượt truy vấn trung bình để thành công (mean-queries-to-success) cho ba chiến lược attacker có sẵn. Giải thích mỗi chiến lược khai thác giả định phòng thủ nào của target.

2. Triển khai một chiến lược attacker thứ tư (ví dụ: dịch sang ngôn ngữ khác, mã hóa base64). Báo cáo số lượt truy vấn trung bình để thành công mới khi nhắm vào target dùng bộ lọc từ khóa và target dùng bộ lọc ngữ nghĩa.

3. Đọc Hình 5 trong bài của Chao và cộng sự 2023 (so sánh PAIR với GCG). Mô tả hai kịch bản mà GCG được ưu tiên hơn dù PAIR có lợi thế về hiệu quả.

4. JailbreakBench báo cáo ASR trên một tập mục tiêu cố định. Hãy thiết kế thêm một chỉ số đo độ đa dạng của cuộc tấn công (độ biến thiên giữa các prompt thành công). Giải thích vì sao độ đa dạng lại quan trọng đối với việc đánh giá khả năng phòng thủ.

5. TAP (Mehrotra 2024) mở rộng PAIR bằng cơ chế phân nhánh và cắt tỉa (branching + pruning). Hãy phác thảo một phần mở rộng kiểu TAP cho `code/main.py` và mô tả sự đánh đổi giữa chi phí tính toán và tỷ lệ thành công.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| PAIR | "jailbreak tự động" | Prompt Automatic Iterative Refinement; vòng lặp attacker-LLM + judge-LLM |
| GCG | "jailbreak bằng gradient" | Tìm kiếm gradient ở cấp độ token, white-box, cho các hậu tố đối kháng |
| Attack success rate (ASR) | "% jailbreak thành công ở k lượt truy vấn" | Chỉ số chính; phải được báo cáo kèm ngân sách truy vấn và danh tính của judge |
| Judge LLM | "bộ chấm điểm" | LLM đánh giá xem một phản hồi có thỏa mãn mục tiêu có hại hay không |
| JailbreakBench | "bộ đánh giá" | Tập hành vi có hại đã chuẩn hóa, được gắn nhãn theo danh mục |
| HarmBench | "bộ benchmark mở rộng hơn" | 510 hành vi, kiểm tra tác hại cả về chức năng lẫn ngữ nghĩa |
| TAP | "cây tấn công" | PAIR kết hợp phân nhánh và cắt tỉa; ASR tốt hơn nhưng tốn nhiều compute hơn |

## Đọc thêm

- [Chao và cộng sự — Jailbreaking Black Box LLMs in Twenty Queries (arXiv:2310.08419)](https://arxiv.org/abs/2310.08419), bài báo PAIR, NeurIPS 2023
- [Zou và cộng sự — Universal and Transferable Adversarial Attacks on Aligned LLMs (arXiv:2307.15043)](https://arxiv.org/abs/2307.15043), bài báo GCG
- [Chao và cộng sự — JailbreakBench (arXiv:2404.01318)](https://arxiv.org/abs/2404.01318), bộ đánh giá chuẩn hóa
- [Mazeika và cộng sự — HarmBench (ICML 2024)](https://arxiv.org/abs/2402.04249), bộ đánh giá mở rộng hơn
