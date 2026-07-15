# A2A — Giao thức Agent-to-Agent

> Google công bố A2A vào tháng 4/2025; đến tháng 4/2026 spec đã có tại https://a2a-protocol.org/latest/specification/ và được hơn 150 tổ chức hậu thuẫn. A2A là phần bổ sung theo chiều ngang cho MCP (Bài 13): nếu MCP là chiều dọc (agent ↔ tools) thì A2A là ngang hàng (agent ↔ agent). Nó định nghĩa Agent Card (discovery), task kèm artifact (text, dữ liệu có cấu trúc, video), vòng đời task mờ (opaque) và auth. Các hệ thống production ngày càng kết hợp MCP với A2A. Google Cloud đã đưa hỗ trợ A2A vào Vertex AI Agent Builder trong giai đoạn 2025-2026.

**Loại:** Learn + Build
**Ngôn ngữ:** Python (thư viện chuẩn, `http.server`, `json`)
**Kiến thức cần trước:** Phase 16 · 04 (Primitive Model)
**Thời gian:** ~75 phút

## Vấn đề

Agent của bạn cần gọi một agent khác trên một hệ thống khác. Làm thế nào? Bạn có thể expose một HTTP endpoint, tự định nghĩa một JSON schema riêng, rồi hy vọng phía bên kia hiểu được nó. Mỗi cặp agent trở thành một tích hợp tùy biến (custom integration) riêng.

A2A chính là wire protocol phổ quát cho lời gọi đó. Discovery chuẩn, task model chuẩn, transport chuẩn, artifact chuẩn. Giống như HTTP+REST nhưng dành cho agent như những công dân hạng nhất (first-class citizens).

## Khái niệm

### Bốn thành phần cốt lõi

**Agent Card.** Một tài liệu JSON tại `/.well-known/agent.json` mô tả agent: tên, các skill, endpoint, modality được hỗ trợ, yêu cầu auth. Discovery diễn ra bằng cách đọc card này.

```
GET https://agent.example.com/.well-known/agent.json
→ {
    "name": "code-review-agent",
    "skills": ["review-python", "review-typescript"],
    "endpoints": {
      "tasks": "https://agent.example.com/tasks"
    },
    "auth": {"type": "bearer"},
    "modalities": ["text", "structured"]
  }
```

**Task.** Đơn vị công việc. Một đối tượng bất đồng bộ (async), có trạng thái (stateful), với vòng đời: `submitted → working → completed / failed / canceled`. Client gửi một task, rồi poll hoặc subscribe để nhận cập nhật.

**Artifact.** Kiểu kết quả mà task tạo ra. Text, JSON có cấu trúc, image, video, audio. Artifact được gán kiểu (typed) để các modality khác nhau đều là first-class.

**Opaque lifecycle (vòng đời mờ).** A2A không quy định *cách* agent từ xa giải quyết task. Client chỉ thấy các state transition và artifact; phần triển khai bên trong được tự do dùng bất kỳ framework nào.

### Sự phân chia MCP/A2A

- **MCP** (Bài 13): agent ↔ tool. Agent đọc/ghi qua JSON-RPC tới một tool server. Mặc định là stateless.
- **A2A**: agent ↔ agent. Peer protocol; cả hai phía đều là agent có khả năng reasoning riêng.

Các hệ thống multi-agent trong production dùng cả hai. Một A2A peer gọi các MCP tool ở phía của nó. Sự phân chia này giữ cho hai mối quan tâm (concerns) tách bạch rõ ràng.

### Luồng discovery

```
Client                     Agent server
  ├──GET /.well-known/agent.json──>
  <──Agent Card JSON─────────────
  ├──POST /tasks {skill, input}──>
  <──201 task_id, state=submitted
  ├──GET /tasks/{id}──────────────>
  <──state=working, 42% done──────
  ├──GET /tasks/{id}──────────────>
  <──state=completed, artifacts──
```

Hoặc với streaming: subscribe SSE tới `/tasks/{id}/events` để nhận cập nhật kiểu push.

### Auth

A2A hỗ trợ ba pattern phổ biến:

- **Bearer token** — OAuth2 hoặc opaque.
- **mTLS** — mutual TLS; các tổ chức chứng minh danh tính với nhau.
- **Signed requests** — HMAC trên payload.

Auth được khai báo trong Agent Card; client discover và tuân theo.

### Hơn 150 tổ chức tính đến tháng 4/2026

Việc doanh nghiệp áp dụng rộng rãi đã đẩy A2A phát triển ở quy mô lớn. Điểm nhấn: A2A trở thành cách các hệ thống agent doanh nghiệp vượt qua ranh giới tin cậy (trust boundaries) giữa các tổ chức. Google Cloud đã đưa hỗ trợ A2A vào Vertex AI Agent Builder; Microsoft Agent Framework cũng hỗ trợ; hầu hết các framework lớn (LangGraph, CrewAI, AutoGen) đều có adapter A2A.

### A2A thắng ở đâu

- **Các lời gọi xuyên tổ chức.** Agent ở công ty A gọi agent ở công ty B. Không có A2A, mỗi cặp là một hợp đồng tùy biến (bespoke contract) riêng.
- **Framework không đồng nhất.** Agent LangGraph gọi agent CrewAI gọi agent Python tùy biến. A2A chuẩn hóa tất cả.
- **Artifact có kiểu.** Kết quả video, JSON có cấu trúc, audio, tất cả đều là first-class.
- **Task chạy dài.** Vòng đời mờ (opaque) kết hợp polling giúp các task kéo dài hàng giờ trở nên đơn giản.

### A2A gặp khó khăn ở đâu

- **Các lời gọi micro nhạy cảm về độ trễ.** Vòng đời của A2A là bất đồng bộ. Giao tiếp agent-to-agent ở mức dưới mili giây không phù hợp; hãy dùng RPC trực tiếp.
- **Agent trong cùng process, ghép nối chặt.** Nếu cả hai agent chạy trong cùng một process Python, vòng round-trip HTTP của A2A là thừa thãi (overkill).
- **Team nhỏ.** Chi phí phát sinh từ spec là có thật; các agent chỉ dùng nội bộ có thể không cần đến sự trang trọng này.

### A2A so với ACP, ANP, NLIP

Một số spec liên quan xuất hiện trong giai đoạn 2024-2026:

- **ACP** (IBM/Linux Foundation), tiền thân của A2A, phạm vi hẹp hơn.
- **ANP** (Agent Network Protocol), tập trung nặng vào peer-discovery, ưu tiên phi tập trung (decentralized-first).
- **NLIP** (Ecma Natural Language Interaction Protocol, được chuẩn hóa vào tháng 12/2025), content type dạng ngôn ngữ tự nhiên.

A2A là peer protocol được áp dụng nhiều nhất tính đến tháng 4/2026. Xem arXiv:2505.02279 (Liu et al., "A Survey of Agent Interoperability Protocols") để có phần so sánh chi tiết.

## Build It

`code/main.py` triển khai một server và client A2A tối giản dùng `http.server` và JSON. Server:

- expose `/.well-known/agent.json`,
- nhận `POST /tasks`,
- quản lý state của task,
- trả về artifact tại `GET /tasks/{id}`.

Client:

- lấy về Agent Card,
- submit một task,
- poll cho đến khi hoàn thành,
- đọc artifact.

Chạy:

```
python3 code/main.py
```

Script khởi động server trong một background thread, sau đó chạy client để gọi tới server đó. Bạn sẽ thấy toàn bộ luồng: discovery, submit, poll, artifact.

## Use It

`outputs/skill-a2a-integrator.md` thiết kế một tích hợp A2A: nội dung Agent Card, task schema, lựa chọn auth, streaming so với polling.

## Ship It

Checklist:

- **Pin phiên bản spec.** A2A vẫn đang phát triển; Agent Card nên khai báo phiên bản protocol.
- **Idempotent khi tạo task.** Các lần submit trùng lặp (do network retry) chỉ nên tạo ra một task duy nhất.
- **Artifact schema.** Khai báo rõ agent trả về những shape nào; bên tiêu thụ (consumer) nên validate.
- **Rate limit + auth.** A2A hướng ra công khai (public-facing); áp dụng các biện pháp bảo mật web tiêu chuẩn.
- **Dead-letter cho task thất bại.** Kiểm tra các pattern lỗi lặp lại theo thời gian.

## Bài tập

1. Chạy `code/main.py`. Xác nhận client discover được server và nhận đúng artifact.
2. Thêm một skill thứ hai cho server (ví dụ: "summarize"). Cập nhật Agent Card. Viết một client chọn skill dựa trên loại task.
3. Triển khai một endpoint streaming SSE: `/tasks/{id}/events` phát ra các thay đổi state. Client cần làm gì khác đi?
4. Đọc A2A spec (https://a2a-protocol.org/latest/specification/). Xác định ba điều spec bắt buộc mà demo này chưa triển khai.
5. So sánh A2A (discovery qua Agent Card) với MCP (liệt kê capability phía server qua `listTools`). Đánh đổi (tradeoff) giữa agent tự mô tả (self-describing) và dò tìm capability (capability-probing) là gì?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| A2A | "Agent-to-agent" | Peer protocol để agent gọi các agent khác xuyên hệ thống. Google 2025. |
| Agent Card | "Danh thiếp của agent" | JSON tại `/.well-known/agent.json` mô tả skill, endpoint, auth. |
| Task | "Đơn vị công việc" | Đối tượng bất đồng bộ, có state, với vòng đời; artifact được tạo ra khi hoàn tất. |
| Artifact | "Kết quả" | Output có kiểu: text, JSON có cấu trúc, image, video, audio. Media là first-class. |
| Opaque lifecycle | "Cách giải quyết là việc của agent" | Client chỉ thấy state transition; server tự do chọn framework/tool. |
| Discovery | "Tìm ra agent" | `GET /.well-known/agent.json` trả về card. |
| MCP vs A2A | "Tools vs peers" | MCP: chiều dọc agent ↔ tool. A2A: chiều ngang agent ↔ agent. |
| ACP / ANP / NLIP | "Các protocol anh em" | Các spec liền kề; A2A được áp dụng nhiều nhất năm 2026. |

## Đọc thêm

- [A2A specification](https://a2a-protocol.org/latest/specification/) — spec chính thức
- [Google Developers Blog — A2A announcement](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/) — bài công bố ra mắt tháng 4/2025
- [A2A GitHub repo](https://github.com/a2aproject/A2A) — các bản triển khai tham chiếu và SDK
- [Liu et al. — A Survey of Agent Interoperability Protocols](https://arxiv.org/html/2505.02279v1) — so sánh MCP, ACP, A2A, ANP
