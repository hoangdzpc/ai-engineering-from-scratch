# Hệ sinh thái nghiên cứu Alignment, MATS, Redwood, Apollo, METR

> Năm tổ chức định hình lớp nghiên cứu alignment ngoài các lab vào năm 2026. MATS (ML Alignment & Theory Scholars): 527+ nhà nghiên cứu kể từ cuối 2021, 180+ bài báo, 10K+ trích dẫn, h-index 47; khóa mùa hè 2024 được thành lập dưới dạng 501(c)(3) với khoảng 90 scholar và 40 mentor; 80% cựu học viên trước 2025 làm việc trong lĩnh vực safety/security, với 200+ người tại Anthropic, DeepMind, OpenAI, UK AISI, RAND, Redwood, METR, Apollo. Redwood Research: applied alignment lab do Buck Shlegeris sáng lập; giới thiệu AI Control (Lesson 10); hợp tác với UK AISI về control safety case. Apollo Research: thực hiện các đánh giá scheming trước khi triển khai (pre-deployment) cho các frontier lab; là tác giả của In-Context Scheming (Lesson 8) và Towards Safety Cases for AI Scheming. METR (Model Evaluation and Threat Research): đánh giá năng lực dựa trên task, nghiên cứu time-horizon cho các task tự trị (autonomous-task); bài "Common Elements of Frontier AI Safety Policies" so sánh các framework của các lab. Eleos AI Research: đánh giá model-welfare trước khi triển khai (Lesson 19); đã thực hiện đánh giá welfare cho Claude Opus 4.

**Loại:** Learn
**Ngôn ngữ:** không có
**Kiến thức cần trước:** Phase 18 · 01-27 (các bài học trước trong Phase 18)
**Thời lượng:** ~45 phút

## Mục tiêu học tập

- Xác định năm tổ chức thuộc hệ sinh thái nghiên cứu alignment ngoài các lab và sản phẩm cốt lõi của từng tổ chức.
- Mô tả quy mô của MATS (số scholar, số bài báo, h-index) và vai trò của nó như một talent pipeline.
- Mô tả chương trình nghiên cứu AI Control của Redwood và mối quan hệ hợp tác với UK AISI.
- Mô tả phương pháp đánh giá dựa trên task của METR.

## Vấn đề

Các frontier lab (Lesson 18) tự thực hiện đánh giá safety nội bộ và chỉ công bố một phần kết quả được chọn lọc. Hệ sinh thái bên ngoài các lab chính là nơi các đánh giá đó được kiểm chứng, nơi các failure mode mới được phát hiện đầu tiên, và nơi nhân tài được đào tạo. Hiểu được hệ sinh thái này giúp ta diễn giải được những phát hiện nghiên cứu nào đang được ai tin tưởng.

## Khái niệm

### MATS (ML Alignment & Theory Scholars)

Khởi động từ cuối 2021. Đây là chương trình mentorship nghiên cứu; các scholar dành 10-12 tuần cùng một nhà nghiên cứu senior để giải quyết một vấn đề alignment cụ thể.

Quy mô (2026):
- 527+ nhà nghiên cứu kể từ khi thành lập.
- 180+ bài báo được xuất bản.
- 10K+ trích dẫn.
- h-index 47.
- Mùa hè 2024: 90 scholar + 40 mentor; được thành lập dưới dạng 501(c)(3).

Kết quả nghề nghiệp: khoảng 80% cựu học viên trước 2025 đang làm việc trong lĩnh vực safety/security. 200+ người tại Anthropic, DeepMind, OpenAI, UK AISI, RAND, Redwood, METR, Apollo.

### Redwood Research

Đây là một applied alignment lab, do Buck Shlegeris sáng lập. Redwood giới thiệu chương trình nghiên cứu AI Control (Lesson 10), hợp tác với UK AISI về control safety case, đồng thời tư vấn cho DeepMind và Anthropic về thiết kế đánh giá.

Các bài báo tiêu biểu: Greenblatt, Shlegeris et al., "AI Control" (arXiv:2312.06942, ICML 2024); Alignment Faking (Greenblatt, Denison, Wright et al., arXiv:2412.14093, phối hợp cùng Anthropic).

Phong cách nghiên cứu: xây dựng threat model cụ thể, giả định đối thủ theo kịch bản xấu nhất (worst-case adversary), thiết kế các protocol cụ thể có thể được stress-test.

### Apollo Research

Thực hiện các đánh giá scheming trước khi triển khai cho các frontier lab. Là tác giả của In-Context Scheming (Lesson 8, arXiv:2412.04984). Là đối tác trong hợp tác huấn luyện anti-scheming với OpenAI năm 2025. Đã xuất bản Towards Safety Cases for AI Scheming (2024).

Phong cách nghiên cứu: đánh giá trong bối cảnh agentic, nơi hành vi deception có thể xuất hiện; phân rã theo ba trụ cột (misalignment, goal-directedness, situational awareness).

### METR (Model Evaluation and Threat Research)

Thực hiện đánh giá năng lực dựa trên task. Nghiên cứu time-horizon cho khả năng hoàn thành task một cách tự trị (autonomous-task). Bài "Common Elements of Frontier AI Safety Policies" (metr.org/common-elements, 2025) so sánh các framework giữa các lab.

Đồng tác giả bản phác thảo safety case cho AI Scheming cùng Apollo.

Phong cách nghiên cứu: đánh giá task theo horizon dài, đo lường năng lực bằng thực nghiệm, tổng hợp framework.

### Eleos AI Research

Thực hiện đánh giá model-welfare trước khi triển khai. Đã thực hiện đánh giá welfare cho Claude Opus 4, được ghi lại trong mục 5.3 của system card. Đây là bên cung cấp phương pháp kiểm chứng độc lập bên ngoài cho các luận điểm liên quan đến welfare trong Lesson 19.

### Dòng chảy của hệ sinh thái

MATS đào tạo các nhà nghiên cứu. Các học viên tốt nghiệp đi vào Anthropic, DeepMind, OpenAI (các đội safety nội bộ của lab) hoặc vào Redwood, Apollo, METR, Eleos (đánh giá bên ngoài). Các bên đánh giá bên ngoài hợp tác với các lab và với UK AISI / CAISI. Các bài xuất bản sau đó lại đóng góp ngược lại vào hệ sinh thái, làm nguồn tư liệu cho khóa MATS tiếp theo.

### Vì sao lớp này quan trọng

Đánh giá chỉ từ một nguồn duy nhất là không đáng tin cậy: lab tự đánh giá model của chính mình sẽ có xung đột lợi ích mang tính cấu trúc. Các bên đánh giá bên ngoài có thể phát hiện và kiểm chứng các failure mode mà lab có thể báo cáo thiếu. Bài báo Sleeper Agents năm 2024 (Lesson 7) là hợp tác giữa Anthropic và Redwood; Alignment Faking cũng là hợp tác Anthropic và Redwood; In-Context Scheming là của Apollo; Anti-Scheming là hợp tác giữa Apollo và OpenAI. Cấu trúc đa tổ chức chính là cơ chế kiểm soát chất lượng.

### Vị trí của bài học này trong Phase 18

Các Lesson 7-11 tham chiếu đến công trình của Redwood và Apollo; Lesson 18 tham chiếu đến so sánh framework của METR; Lesson 19 tham chiếu đến Eleos. Lesson 28 chính là bản đồ tổ chức tường minh cho hệ sinh thái mà phần còn lại của Phase này dựa vào.

## Thực hành

Không có code. Hãy đọc bài "Common Elements of Frontier AI Safety Policies" của METR như một ví dụ về cách tổng hợp bên ngoài (external synthesis) tạo thêm giá trị cho công việc chính sách nội bộ của các lab.

## Sản phẩm đầu ra

Bài học này tạo ra `outputs/skill-ecosystem-map.md`. Với một luận điểm hoặc đánh giá alignment cho trước, tài liệu này xác định tổ chức liên quan, kênh xuất bản, phong cách phương pháp luận, và đối chiếu chéo với các tổ chức đối ứng đã biết.

## Bài tập

1. Chọn một bài báo từ Lesson 7-15 và xác định các tổ chức liên quan. Đối chiếu chéo các tác giả với danh sách cựu học viên MATS và các mối liên hệ hiện tại trong hệ sinh thái.

2. Đọc bài "Common Elements of Frontier AI Safety Policies" của METR. Xác định ba điểm hội tụ liên lab (cross-lab convergence) mà bài viết nhấn mạnh và hai điểm khác biệt lớn nhất.

3. Kết quả nghề nghiệp của MATS cho thấy khoảng 80% làm về safety/security. Hãy lập luận xem áp lực chọn lọc này là mang tính thích ứng (đào tạo cho cả lĩnh vực) hay mang tính thiên lệch (lọc bỏ các quan điểm khác biệt/heterodox).

4. Redwood và Apollo đều làm việc về control/scheming nhưng theo phong cách khác nhau. Chọn một failure mode và mô tả cách mỗi tổ chức sẽ điều tra vấn đề đó.

5. Eleos AI là tổ chức duy nhất chuyên thuần về model-welfare. Hãy thiết kế một tổ chức giả định thứ hai tập trung vào một câu hỏi khác liên quan đến welfare (cognitive liberty, robotic embodiment, v.v.) và trình bày phương pháp luận của tổ chức đó.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| MATS | "chương trình mentorship" | ML Alignment & Theory Scholars; 527+ nhà nghiên cứu kể từ 2021 |
| Redwood Research | "control lab" | Applied alignment; tác giả AI Control; đối tác của UK AISI |
| Apollo Research | "đánh giá scheming" | Đánh giá scheming trước khi triển khai cho các frontier lab |
| METR | "đánh giá task-horizon" | Đánh giá năng lực dựa trên task; tổng hợp framework |
| Eleos AI | "welfare lab" | Đánh giá model-welfare trước khi triển khai |
| Talent pipeline | "MATS -> labs" | Học viên tốt nghiệp MATS đi vào Anthropic, DM, OpenAI, Redwood, Apollo, METR |
| External evaluation | "kiểm tra ngoài lab" | Đánh giá không do bên tạo ra model thực hiện; giúp tăng độ tin cậy |

## Tài liệu tham khảo thêm

- [MATS (ML Alignment & Theory Scholars)](https://www.matsprogram.org/) , chương trình mentorship
- [Redwood Research](https://www.redwoodresearch.org/) , các bài báo về AI Control
- [Apollo Research](https://www.apolloresearch.ai/) , các đánh giá scheming
- [METR , Common Elements of Frontier AI Safety Policies](https://metr.org/blog/2025-03-26-common-elements-of-frontier-ai-safety-policies/) , so sánh framework
- [Eleos AI Research](https://www.eleosai.org/research) , phương pháp luận model welfare
