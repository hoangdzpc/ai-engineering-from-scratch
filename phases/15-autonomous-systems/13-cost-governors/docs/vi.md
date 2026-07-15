# Action Budgets, Iteration Caps, và Cost Governors

> Chi phí LLM hàng tháng của một agent thương mại điện tử tầm trung nhảy từ $1.200 lên $4.800 sau khi team bật skill "order-tracking". Đây không phải lỗi định giá. Đây là một agent tìm ra một vòng lặp mới và cứ thế chi tiêu bên trong nó. Agent Governance Toolkit của Microsoft (2 tháng 4, 2026) hệ thống hóa tuyến phòng thủ cho loại lỗi này: `max_tokens` theo mỗi request, ngân sách token và tiền theo mỗi task, cap theo ngày/tháng, iteration cap, tiered model routing, prompt caching, context windowing, HITL checkpoint trên các hành động tốn kém, kill switch khi vỡ ngân sách. Claude Code Agent SDK của Anthropic cung cấp cùng những nguyên lý này dưới tên gọi khác. Financial velocity limit, ví dụ cắt quyền truy cập nếu chi tiêu vượt $50 trong 10 phút, bắt được vòng lặp nhanh hơn nhiều so với cap hàng tháng.

**Type:** Learn
**Languages:** Python (stdlib, layered cost-governor simulator)
**Prerequisites:** Phase 15 · 10 (Permission modes), Phase 15 · 12 (Durable execution)
**Time:** ~60 phút

## Vấn Đề

Autonomous agent tiêu tiền thật ở mỗi turn. Output tệ của một chatbot chỉ là một câu trả lời tệ; một vòng lặp tệ của agent là một hóa đơn. Thuật ngữ được ngành công nghiệp ghi nhận cho kiểu lỗi này là "Denial of Wallet", tức agent cứ tiếp tục reasoning, tiếp tục gọi tool, tiếp tục bị tính phí, và không gì cản nó lại vì không có gì được thiết kế để làm việc đó.

Giải pháp không phải là một con số duy nhất. Đó là một chồng giới hạn (stack of limits) ở nhiều mốc thời gian và độ chi tiết khác nhau: theo request, theo task, theo giờ, theo ngày, theo tháng. Một stack được thiết kế tốt sẽ bắt được một vòng lặp chạy trốn (runaway loop) trong vài phút, một rò rỉ chậm (slow leak) trong vài giờ, và một bản release lỗi trong vòng một ngày. Cùng một stack đó cũng giữ cho ngân sách tồn tại được, khi agent hoạt động dài hạn và tự trị.

Đây là một bài học kỹ thuật: phần toán học ở đây rất đơn giản, kỷ luật thực thi mới là chỗ các team hay thất bại. Danh sách giới hạn dưới đây đều được nêu tên hoặc trong Microsoft Agent Governance Toolkit hoặc trong tài liệu Anthropic Claude Code Agent SDK.

## Khái Niệm

### Cost-governor stack

1. **`max_tokens` theo mỗi request.** Đơn giản. Ngăn bất kỳ lệnh gọi nào phát sinh một completion không giới hạn.
2. **Ngân sách token theo task.** Trong toàn bộ một lượt chạy, không được vượt quá N token. Dừng cứng khi chạm cap.
3. **Ngân sách tiền theo task.** Tương tự token nhưng tính bằng tiền tệ. `max_budget_usd` trong Claude Code.
4. **Cap theo mỗi tool call.** Không quá N lần gọi `WebFetch`, N lần gọi `shell_exec`, v.v.
5. **Iteration cap (`max_turns`).** Tổng số vòng lặp của agent loop; ngăn các vòng lặp reasoning vô hạn.
6. **Cap theo phút / giờ / ngày / tháng.** Cửa sổ trượt (rolling window). Bắt được rò rỉ ở nhiều mốc thời gian khác nhau.
7. **Financial velocity limit.** Ví dụ, "nếu chi tiêu vượt $50 trong 10 phút, cắt quyền truy cập." Bắt được đợt đốt tiền do vòng lặp trước khi cap hàng tháng kích hoạt.
8. **Tiered model routing.** Mặc định dùng model nhỏ hơn; chỉ leo thang lên model lớn hơn khi một classifier đánh giá task xứng đáng.
9. **Prompt caching.** System prompt và context ổn định được lưu trong cache phía provider; chi phí token khi gửi lại gần như bằng không.
10. **Context windowing.** Compaction / tóm tắt để giữ context đang hoạt động dưới một ngưỡng; giảm chi phí token trực tiếp.
11. **HITL checkpoint trên các hành động tốn kém.** Trước một hành động được biết là tốn kém (tool call kéo dài, tải xuống dung lượng lớn, nâng cấp model đắt đỏ), yêu cầu một cú chạm xác nhận của con người.
12. **Kill switch khi vỡ ngân sách.** Session bị hủy bỏ ngay khi bất kỳ cap nào kích hoạt. Việc chạm cap được ghi lại; cần một luồng bật lại riêng biệt.

### Vì sao cần cả stack, không chỉ một cap

Một cap hàng tháng duy nhất chỉ bắt được một agent chạy trốn sau khi ví tiền đã cạn. Một cap theo request duy nhất không bắt được gì ở cấp độ session. Các kiểu lỗi khác nhau đòi hỏi các mốc thời gian khác nhau:

- **Vòng lặp chạy trốn** (agent kẹt trong một retry 5 giây): bị bắt bởi velocity limit.
- **Rò rỉ chậm** (agent làm nhiều gấp ~2 lần khối lượng công việc dự kiến mỗi task): bị bắt bởi cap hàng ngày.
- **Bản release lỗi** (phiên bản mới dùng gấp 5 lần token): bị bắt bởi cap hàng tuần / hàng tháng.
- **Đợt tăng vọt hợp lệ** (nhu cầu thực, không phải bug): bị bắt bởi cap theo giờ / ngày kèm log rõ ràng.

### Bề mặt ngân sách của Claude Code

Claude Code Agent SDK phơi bày (theo tài liệu công khai):

- `max_turns`, iteration cap.
- `max_budget_usd`, cap về tiền; session bị hủy khi vỡ cap.
- `allowed_tools` / `disallowed_tools`, danh sách cho phép và danh sách cấm tool.
- Các hook point trước khi dùng tool, để tính chi phí (cost-accounting) tùy chỉnh.

Kết hợp với thang permission-mode (Bài 10). Một session `autoMode` mà không có `max_budget_usd` là một autonomy không được quản trị (ungoverned). Anthropic đã nói rõ rằng Auto Mode đòi hỏi phải có kiểm soát ngân sách; classifier là một trục hoàn toàn độc lập với chi phí.

### EU AI Act, OWASP Agentic Top 10

Microsoft Agent Governance Toolkit bao phủ OWASP Agentic Top 10 và các yêu cầu của EU AI Act Article 14 (giám sát của con người). Đối với môi trường production tại EU, việc logging và thực thi cap không phải là tùy chọn.

### Ca thực tế $1.200 → $4.800

Ca thực tế trong tài liệu Microsoft: một agent thương mại điện tử có chi phí hàng tháng tăng gấp ba sau khi một tool mới được thêm vào. Tool đó cho phép agent poll trạng thái đơn hàng trong mỗi session. Không có phát hiện vòng lặp. Không có cap theo tool. Không có cảnh báo khi tăng trưởng theo tuần. Giải pháp là thêm một cap theo tool cộng với một cảnh báo tăng trưởng hàng ngày. Đây là một khuôn mẫu: mỗi bề mặt tool mới là một vòng lặp tiềm ẩn mới; mỗi tool mới cần cap riêng và cảnh báo riêng của nó.

## Thực Hành

`code/main.py` mô phỏng một lượt chạy agent có và không có layered cost-governor stack. Agent mô phỏng trôi dạt vào một vòng lặp polling sau vài turn; layered stack bắt được nó trong cửa sổ velocity, trong khi một cap hàng tháng duy nhất sẽ không kích hoạt cho đến vài ngày sau.

## Ship It

`outputs/skill-agent-budget-audit.md` audit cost-governor stack của một agent deployment được đề xuất và gắn cờ các lớp bị thiếu.

## Bài Tập

1. Chạy `code/main.py`. Xác nhận velocity limit kích hoạt trước iteration cap trên một quỹ đạo polling-loop. Giờ tắt velocity limit và đo xem agent "tiêu" bao nhiêu trước khi iteration cap bắt được nó.

2. Thiết kế một bộ cap theo tool cho một browser agent (Bài 11). Tool nào cần cap chặt nhất? Tool nào có thể chạy không giới hạn mà không rủi ro?

3. Đọc tài liệu Microsoft Agent Governance Toolkit. Liệt kê mọi loại cap mà toolkit nêu tên. Map từng loại vào một trong các kiểu lỗi (runaway loop, slow leak, bad release, surge).

4. Định giá một lượt chạy qua đêm không có người giám sát cho một task thực tế (ví dụ, "triage 50 issue trong một repo"). Đặt `max_budget_usd` ở mức gấp 2 lần điểm ước lượng của bạn. Giải thích vì sao chọn hệ số 2x.

5. `max_budget_usd` của Claude Code kích hoạt dựa trên tổng chi phí session. Thiết kế một velocity limit bổ sung mà bạn sẽ thực thi ở bên ngoài. Điều gì kích hoạt việc cắt truy cập, và việc bật lại (re-enable) trông như thế nào?

## Thuật Ngữ Chính

| Term | Người ta hay nói | Nó thực sự nghĩa là gì |
|---|---|---|
| Denial of Wallet | "Hóa đơn chạy trốn" | Vòng lặp của agent sinh ra chi tiêu mà không có cap nào chặn lại |
| max_tokens | "Cap theo request" | Trần cho kích thước của một completion đơn lẻ |
| max_turns | "Iteration cap" | Trần cho số vòng lặp agent loop trong một session |
| max_budget_usd | "Kill switch tiền" | Cap chi phí session; hủy bỏ khi vỡ cap |
| Velocity limit | "Rate cap" | Giới hạn chi tiêu theo một cửa sổ ngắn (ví dụ, $50 / 10 phút) |
| Tiered routing | "Model nhỏ trước" | Mặc định dùng model rẻ; chỉ leo thang khi classifier thấy cần thiết |
| Prompt caching | "System prompt được cache" | Cache phía provider giảm chi phí token khi gửi lại xuống gần như bằng không |
| HITL checkpoint | "Cổng phê duyệt của con người" | Yêu cầu một cú chạm của con người trước một hành động tốn kém |

## Đọc Thêm

- [Anthropic Claude Code Agent SDK, agent loop và budgets](https://code.claude.com/docs/en/agent-sdk/agent-loop), `max_turns`, `max_budget_usd`, tool allowlist.
- [Microsoft Agent Framework, human-in-the-loop và governance](https://learn.microsoft.com/en-us/agent-framework/workflows/human-in-the-loop), cost-governor checkpoint.
- [Anthropic, Claude Managed Agents overview](https://platform.claude.com/docs/en/managed-agents/overview), kiểm soát chi phí phía provider.
- [Anthropic, Prompt caching (Claude API docs)](https://platform.claude.com/docs/en/prompt-caching), cơ chế caching.
- [Anthropic, Measuring agent autonomy in practice](https://www.anthropic.com/research/measuring-agent-autonomy), hồ sơ chi phí cho agent dài hạn.
