# Role Specialization (Chuyên môn hóa vai trò) - Planner, Critic, Executor, Verifier

> Đây là cách phân rã multi-agent phổ biến nhất năm 2026: một agent lập kế hoạch (plan), một agent thực thi (execute), một agent phê bình (critique) hoặc xác minh (verify). MetaGPT (arXiv:2308.00352) hình thức hóa điều này thành các SOP (Standard Operating Procedure) được mã hóa vào role prompt - Product Manager, Architect, Project Manager, Engineer, QA Engineer - theo công thức `Code = SOP(Team)`. ChatDev (arXiv:2307.07924) nối chuỗi designer, programmer, reviewer, tester qua một "chat chain", kèm theo cơ chế "communicative dehallucination" (agent chủ động hỏi lại khi thiếu thông tin). Verifier chính là mắt xích chịu tải quan trọng nhất: Cemri và cộng sự (MAST, arXiv:2503.13657) chỉ ra rằng mọi thất bại của hệ multi-agent đều có thể truy ngược về việc thiếu hoặc hỏng bước verification. PwC báo cáo mức tăng độ chính xác gấp 7 lần (10% lên 70%) nhờ các vòng lặp validation có cấu trúc trong CrewAI.

**Loại bài:** Học + Thực hành (Learn + Build)
**Ngôn ngữ:** Python (thư viện chuẩn - stdlib)
**Kiến thức cần có trước:** Phase 16 · 04 (Primitive Model), Phase 16 · 05 (Supervisor)
**Thời gian:** ~60 phút

## Vấn đề

Các hệ multi-agent chung chung tạo ra kết quả chung chung. Ba coder trong một group chat sẽ viết ra ba phiên bản khác nhau của cùng một đoạn code tầm thường. Bạn có thể thêm nhiều agent hơn, thêm nhiều vòng lặp hơn, nhưng vẫn không vượt qua được ngưỡng chất lượng.

Giải pháp không phải là thêm agent, mà là các agent *khác nhau*. Hãy gán các vai trò (role) riêng biệt. Cho critic những công cụ mà planner không có. Cho verifier một bộ test khách quan. Khi đó hệ thống sẽ có sự bất đồng nội bộ dựa trên cơ sở sửa lỗi thực chất, chứ không chỉ là đoán mò song song.

## Khái niệm

### Bốn vai trò kinh điển

**Planner.** Đọc mục tiêu, tạo ra danh sách các bước hoặc một spec (bản đặc tả). Công cụ: knowledge retrieval, tài liệu. Đầu ra: một plan có cấu trúc.

**Executor.** Đọc từng bước trong plan, tạo ra artifact (sản phẩm). Công cụ: các công cụ làm việc thực sự (trình biên dịch code, shell, API client). Đầu ra: artifact.

**Critic.** Đọc đầu ra của executor và đối chiếu với ý định của planner. Công cụ: quyền truy cập chỉ đọc (read-only) vào artifact, static analysis. Đầu ra: chấp nhận/từ chối kèm lý do.

**Verifier.** Đọc artifact và chạy một kiểm tra tất định (deterministic check). Công cụ: test runner, type checker, schema validator. Đầu ra: pass/fail kèm bằng chứng.

Critic mang tính chủ quan, có quan điểm riêng, thường dựa trên LLM. Verifier mang tính khách quan, tất định, thường dựa trên code. Đây là hai vai trò hoàn toàn khác nhau.

### Mẫu SOP của MetaGPT

MetaGPT (arXiv:2308.00352) mã hóa các SOP về software engineering thành role prompt:

- **Product Manager** viết PRD.
- **Architect** tạo ra thiết kế hệ thống.
- **Project Manager** chia nhỏ task.
- **Engineer** triển khai.
- **QA Engineer** chạy test.

Mỗi role có một input/output schema nghiêm ngặt. Role prompt nói rõ role đó *là gì* và *phải tạo ra* thứ gì. Công thức `Code = SOP(Team)` - các SOP tất định biến một đội gồm nhiều LLM thành một pipeline có thể dự đoán được.

### Cơ chế communicative dehallucination của ChatDev

ChatDev bổ sung một bước quan trọng: khi executor cần một chi tiết cụ thể mà plan chưa đề cập, nó sẽ chủ động hỏi lại designer trước khi tiếp tục. Điều này ngăn chặn lỗi kinh điển của LLM là "bịa" ra chi tiết đó một cách hợp lý.

Triển khai: role prompt bao gồm câu "khi bạn cần thông tin cụ thể mà chưa được cung cấp, hãy hỏi role liên quan theo tên trước khi tạo ra output."

### Tại sao verifier quan trọng nhất

Cemri và cộng sự (MAST) đã truy vết 1642 lỗi thực thi trong hệ multi-agent. 21.3% trong số đó là verification gap (khoảng trống xác minh) - hệ thống đưa ra câu trả lời mà không ai kiểm tra. 79% còn lại thường bắt nguồn từ việc "có một bước kiểm tra nhưng thất bại âm thầm hoặc không bao giờ được chạy". Verification là vai trò chịu tải quan trọng nhất.

PwC báo cáo (các triển khai CrewAI, 2025) rằng việc thêm một vòng lặp validation có cấu trúc đã đưa độ chính xác từ 10% lên 70%. Tăng gấp 7 lần chỉ nhờ một role.

### Critic khác gì verifier

- Critic là một LLM đánh giá artifact về mặt chất lượng. Mang tính chủ quan. Có thể bị đánh lừa bởi văn phong nghe có vẻ hợp lý.
- Verifier là một chương trình tất định chạy trên artifact. Mang tính khách quan. Đưa ra pass/fail kèm bằng chứng.

Hãy dùng cả hai. Critic bắt được các vấn đề về "gu" (taste) mà verifier không thể diễn đạt được. Verifier bắt được các bug mà critic không thể thấy vì chúng chỉ xuất hiện lúc runtime.

### Anti-pattern cần tránh

Mọi role trong hệ thống của bạn đều là LLM, và output của mọi role đều là "trông ổn đấy" (looks good to me). Đây là failure mode kinh điển theo MAST. Hãy thêm ít nhất một verifier mà kết quả pass/fail được quyết định bởi code, không phải bởi LLM.

### Ánh xạ sang các framework

- **CrewAI** - `Agent(role, goal, backstory)` là bề mặt chuyên môn hóa kinh điển nhất.
- **LangGraph** - các node có thể có prompt chuyên biệt riêng; các edge (cạnh) ép buộc pipeline phải tuân theo thứ tự.
- **AutoGen** - các ConversableAgent gắn với role cụ thể, đặt tên ngắn gọn trong một GroupChat.
- **OpenAI Agents SDK** - các handoff tool giữa các Agent đã được chuyên môn hóa theo role.

## Thực hành (Build It)

`code/main.py` triển khai một pipeline 4 role để xây dựng một hàm Python đơn giản:

- **Planner** tạo ra một spec.
- **Executor** sinh ra một chuỗi code.
- **Critic** (mô phỏng bằng LLM) gắn cờ các vấn đề rõ ràng.
- **Verifier** chạy đoạn code được sinh ra trong một sandbox (`exec`) đối chiếu với một test case.

Demo chạy hai lần: một lần executor tạo ra code đúng (cả critic và verifier đều pass), một lần executor tạo ra code sai spec (critic bỏ lỡ bug vì nó trông có vẻ hợp lý, nhưng verifier bắt được vì test thất bại).

Chạy:

```
python3 code/main.py
```

## Ứng dụng (Use It)

`outputs/skill-role-designer.md` nhận vào một task và tạo ra danh sách role (3-5 role), input/output schema cho từng role, và kiểm tra của verifier. Hãy dùng bước này trước khi nối các agent vào một framework thực tế.

## Triển khai thực tế (Ship It)

Checklist:

- **Ít nhất một verifier tất định.** Không bao giờ để toàn bộ hệ thống chỉ dựa vào LLM.
- **I/O schema rõ ràng cho từng role.** Planner trả về một spec, không phải văn xuôi; executor đọc theo schema đó.
- **Communicative dehallucination.** Executor phải hỏi lại planner khi thiếu thông tin; tuyệt đối không tự bịa ra.
- **Thứ tự critic/verifier.** Chạy critic trước (rẻ, bắt các vấn đề thiết kế), verifier sau (chậm hơn, bắt bug).
- **Ngân sách vòng lặp (loop budget).** Tối đa 2 vòng critic-executor sửa lại trước khi leo thang lên con người.

## Bài tập

1. Chạy `code/main.py` và quan sát cách verifier bắt được bug mà critic bỏ lỡ. Thêm một static-analysis check (đếm số lần xuất hiện của `return`) như một verifier bổ sung. Nó bắt được điều gì mà test lúc runtime không bắt được?
2. Thêm một role thứ 5: "requirements analyst" (chuyên viên phân tích yêu cầu), chuyên dịch mong muốn của người dùng thành spec sẵn sàng cho planner. Những yêu cầu communicative dehallucination nào nên được đẩy lên role này?
3. Đọc MetaGPT phần 3 ("Agents"). Liệt kê input/output schema của từng role trong số 5 role của MetaGPT.
4. Đọc sơ đồ chat-chain của ChatDev (arXiv:2307.07924 Figure 3). Xác định vị trí mà communicative dehallucination phá vỡ một vòng lặp mà nếu không có nó sẽ trở thành vòng lặp vô hạn.
5. Mức tăng độ chính xác gấp 7 lần của PwC đến từ các vòng lặp verification. Hãy giả định ba loại task mà việc thêm verifier sẽ không giúp ích gì, tức là việc kiểm tra tất định tính đúng đắn là bất khả thi hoặc quá tốn kém.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Role specialization | "Các agent khác nhau, công việc khác nhau" | Các system prompt riêng biệt được tinh chỉnh cho vai trò planner/executor/critic/verifier. |
| SOP pattern | "SOP (quy trình vận hành chuẩn) được mã hóa" | Cách MetaGPT định hình: I/O schema nghiêm ngặt cho mỗi role biến một đội thành một pipeline. |
| Communicative dehallucination | "Hỏi trước khi bịa" | Mẫu hình của ChatDev: executor hỏi planner khi thiếu chi tiết thay vì tự bịa ra. |
| Critic | "Người đánh giá bằng LLM" | Người đánh giá mang tính chủ quan, có quan điểm riêng. Bắt được các vấn đề về gu (taste). Có thể bị đánh lừa bởi văn phong hợp lý. |
| Verifier | "Kiểm tra tất định" | Pass/fail dựa trên code. Test runner, type checker, schema validator. Không thể bị đánh lừa. |
| Verification gap | "Không ai kiểm tra" | 21.3% các lỗi trong MAST. Câu trả lời được đưa ra mà thiếu một bước kiểm tra lẽ ra đã bắt được bug. |
| Revision loop | "Critic trả lại để sửa" | Việc critic từ chối sẽ kích hoạt executor chạy lại kèm phản hồi. Cần có ngân sách (budget) giới hạn. |
| All-LLM anti-pattern | "Trông ổn đấy" | Mọi role đều là LLM, không có kiểm tra tất định nào. Failure mode kinh điển theo MAST. |

## Tài liệu tham khảo thêm

- [Hong và cộng sự - MetaGPT: Meta Programming for Multi-Agent Collaboration](https://arxiv.org/abs/2308.00352) - bài báo tham chiếu gốc về SOP-as-role-prompt
- [Qian và cộng sự - Communicative Agents for Software Development (ChatDev)](https://arxiv.org/abs/2307.07924) - chat chain + communicative dehallucination
- [Cemri và cộng sự - Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) - phân loại MAST; verification gap chiếm 21.3% các lỗi
- [Tài liệu CrewAI - Agent roles](https://docs.crewai.com/en/introduction) - bề mặt đặc tả role trong thực tế sản xuất
