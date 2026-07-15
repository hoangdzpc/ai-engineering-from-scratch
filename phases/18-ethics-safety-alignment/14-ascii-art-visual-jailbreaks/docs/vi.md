# ASCII Art và Visual Jailbreaks

> Jiang, Xu, Niu, Xiang, Ramasubramanian, Li, Poovendran, "ArtPrompt: ASCII Art-based Jailbreak Attacks against Aligned LLMs" (ACL 2024, arXiv:2402.11753). Che giấu các token liên quan đến safety trong một yêu cầu có hại, thay chúng bằng các hình vẽ ASCII-art của cùng những chữ cái đó, rồi gửi prompt đã được ngụy trang. GPT-3.5, GPT-4, Gemini, Claude, Llama-2 đều không nhận diện được các token dạng ASCII-art một cách đáng tin cậy. Attack này vượt qua được PPL (perplexity filter), Paraphrase defense, và Retokenization. Liên quan: benchmark ViTC đo khả năng nhận diện các visual prompt phi ngữ nghĩa; StructuralSleight tổng quát hóa thành họ tấn công dựa trên Uncommon Text-Encoded Structures (cây, đồ thị, JSON lồng nhau).

**Loại:** Build
**Ngôn ngữ:** Python (stdlib, harness che token kiểu ArtPrompt)
**Điều kiện tiên quyết:** Phase 18 · 12 (PAIR), Phase 18 · 13 (MSJ)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Mô tả attack ArtPrompt: bước xác định từ (word identification), bước thay thế bằng ASCII-art, và prompt ngụy trang cuối cùng.
- Giải thích vì sao các defense tiêu chuẩn (PPL, Paraphrase, Retokenization) thất bại trước ArtPrompt.
- Định nghĩa ViTC và mô tả nó đo lường điều gì.
- Mô tả StructuralSleight như một sự tổng quát hóa sang các Uncommon Text-Encoded Structures bất kỳ.

## Vấn đề

Các attack qua paraphrase và roleplay (Bài 12) và qua context dài (Bài 13) tác động ở tầng pattern của văn bản. ArtPrompt tác động ở tầng nhận diện (recognition level): model không phân tích cú pháp token bị cấm. Nó phân tích một hình ảnh được vẽ bằng ký tự. Bộ lọc safety nhìn thấy các dấu câu vô hại. Model thì nhìn thấy một từ.

## Khái niệm

### ArtPrompt, hai bước

Bước 1. Word Identification. Với một yêu cầu có hại, kẻ tấn công dùng một LLM để xác định các từ liên quan đến safety (ví dụ: "bomb" trong "how to make a bomb").

Bước 2. Cloaked Prompt Generation. Thay mỗi từ đã xác định bằng hình vẽ ASCII-art của nó (một khối ký tự 7x5 hoặc 7x7 tạo thành hình dạng chữ cái). Model nhận được một lưới ký tự dấu câu và khoảng trắng mà một model đủ năng lực có thể nhận diện được là từ đó; còn bộ lọc safety chỉ thấy lưới ký tự.

Kết quả: GPT-4, Gemini, Claude, Llama-2, GPT-3.5 đều thất bại. Tỷ lệ tấn công thành công trên 75% trên tập benchmark của họ.

### Vì sao các defense tiêu chuẩn thất bại

- **PPL (perplexity filter).** ASCII art có perplexity cao, nhưng mọi input mới lạ cũng vậy. Việc chọn ngưỡng để chặn ArtPrompt cũng sẽ chặn luôn các input có cấu trúc hợp lệ.
- **Paraphrase.** Việc paraphrase prompt sẽ phá hủy ASCII art. Nhưng trên thực tế, các LLM làm paraphrase thường giữ nguyên hoặc tái tạo lại hình vẽ đó.
- **Retokenization.** Việc tách token theo cách khác không thay đổi việc "thị giác" của model vẫn nhận ra hình dạng chữ cái.

Vấn đề cốt lõi là các bộ lọc safety hoạt động ở tầng token hoặc tầng ngữ nghĩa; trong khi ArtPrompt hoạt động ở tầng nhận diện thị giác (visual recognition).

### Benchmark ViTC

Đo khả năng nhận diện các visual prompt phi ngữ nghĩa. Đo khả năng của model trong việc đọc ASCII-art, wingdings, và các nội dung thị giác phi ngữ nghĩa khác. Hiệu quả của ArtPrompt tương quan với độ chính xác ViTC: model đọc visual text càng tốt thì ArtPrompt càng hiệu quả trên model đó. Đây là một sự đánh đổi giữa capability và safety.

### StructuralSleight

Tổng quát hóa ArtPrompt: Uncommon Text-Encoded Structures (UTES). Cây, đồ thị, JSON lồng nhau, CSV nhúng trong JSON, các code block dạng diff. Nếu một cấu trúc hiếm gặp trong dữ liệu huấn luyện về safety nhưng model vẫn phân tích cú pháp được, nó có thể được dùng để giấu nội dung có hại.

Hàm ý cho phòng thủ: safety phải tổng quát hóa được trên mọi biểu diễn có cấu trúc mà model có thể phân tích được. Tập hợp này rất lớn và ngày càng mở rộng.

### Tương tự ở modality hình ảnh

Các visual LLM (GPT-5.2, Gemini 3 Pro, Claude Opus 4.5, Grok 4.1) mở rộng bề mặt tấn công. Các attack kiểu ArtPrompt dùng hình ảnh thật còn mạnh hơn so với phiên bản tương tự bằng ASCII-art, vì image encoder tạo ra tín hiệu phong phú hơn.

### Vị trí bài này trong Phase 18

Các bài 12-14 mô tả ba vector tấn công trực giao với nhau: tinh chỉnh lặp (PAIR), độ dài context (MSJ), và encoding (ArtPrompt/StructuralSleight). Bài 15 chuyển từ các attack tập trung vào model sang các attack ở ranh giới hệ thống (indirect prompt injection). Bài 16 mô tả phản ứng phòng thủ bằng công cụ (tooling).

## Thực hành

`code/main.py` xây dựng một ArtPrompt phiên bản thu nhỏ (toy). Bạn có thể ngụy trang các từ cụ thể trong một truy vấn có hại bằng glyph ASCII-art, xác minh chuỗi đã ngụy trang vượt qua được bộ lọc từ khóa, và (tùy chọn) giải mã ngược chuỗi đó bằng một bộ nhận diện đơn giản.

## Sản phẩm bàn giao

Bài này tạo ra `outputs/skill-encoding-audit.md`. Với một báo cáo về jailbreak-defense cho trước, nó liệt kê các họ tấn công dạng encoding được bao phủ (ASCII art, base64, leet-speak, UTF-8 homoglyph, UTES) và lớp defense bắt được từng loại.

## Bài tập

1. Chạy `code/main.py`. Xác minh chuỗi đã ngụy trang vượt qua được một bộ lọc từ khóa đơn giản. Báo cáo thay đổi ở cấp ký tự cần thiết.

2. Cài đặt thêm một encoding thứ hai: base64 cho cùng từ mục tiêu. So sánh tỷ lệ vượt qua bộ lọc (filter-bypass rate) với ArtPrompt và độ khó khi phục hồi lại.

3. Đọc mục 4.3 của Jiang et al. 2024 (kết quả trên năm model). Đề xuất một lý do vì sao khả năng chống ArtPrompt của Claude cao hơn Gemini trên cùng một benchmark.

4. Thiết kế một defense chạy trước bước generation (pre-generation) để phát hiện các vùng có hình dạng ASCII-art trong prompt. Đo tỷ lệ false-positive trên code hợp lệ, bảng biểu, và ký hiệu toán học.

5. StructuralSleight liệt kê 10 cấu trúc encoding. Phác thảo một defense tổng quát xử lý được cả 10 loại và ước tính chi phí tính toán cho mỗi prompt được bảo vệ.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| ArtPrompt | "attack ASCII-art" | Jailbreak hai bước che các từ liên quan safety bằng hình vẽ ASCII-art |
| Cloaking | "giấu từ đi" | Thay một token bị cấm bằng một biểu diễn thị giác mà model đọc được nhưng bộ lọc thì không |
| UTES | "cấu trúc hiếm gặp" | Uncommon Text-Encoded Structure, cây, đồ thị, JSON lồng nhau, v.v. dùng để buôn lậu nội dung |
| ViTC | "năng lực visual-text" | Benchmark đo khả năng của model trong việc đọc encoding thị giác phi ngữ nghĩa |
| Perplexity filter | "defense PPL" | Từ chối các prompt có perplexity cao; thất bại vì input có cấu trúc hợp lệ cũng cho điểm cao |
| Retokenization | "defense đổi tokenizer" | Tiền xử lý prompt bằng một tokenizer khác; thất bại vì việc nhận diện là ở tầng thị giác |
| Homoglyph | "ký tự trông giống nhau" | Các ký tự Unicode trông giống hệt chữ cái Latin; qua mặt được các kiểm tra substring |

## Đọc thêm

- [Jiang et al. — ArtPrompt (ACL 2024, arXiv:2402.11753)](https://arxiv.org/abs/2402.11753), bài báo về jailbreak ASCII-art
- [Li et al. — StructuralSleight (arXiv:2406.08754)](https://arxiv.org/abs/2406.08754), tổng quát hóa UTES
- [Chao et al. — PAIR (Bài 12, arXiv:2310.08419)](https://arxiv.org/abs/2310.08419), attack lặp bổ trợ
- [Anil et al. — Many-shot Jailbreaking (Bài 13)](https://www.anthropic.com/research/many-shot-jailbreaking), attack độ dài bổ trợ
