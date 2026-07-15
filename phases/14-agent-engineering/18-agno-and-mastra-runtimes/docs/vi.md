# Agno và Mastra: Production Runtime

> Agno (Python) và Mastra (TypeScript) là cặp production runtime tiêu biểu của năm 2026. Agno nhắm tới việc khởi tạo agent ở tầm microsecond và các FastAPI backend không lưu trạng thái (stateless). Mastra cung cấp agent, tool, workflow, unified model routing, cùng composite storage, tất cả xây trên nền Vercel AI SDK.

**Loại:** Học
**Ngôn ngữ:** Python, TypeScript
**Kiến thức cần có trước:** Phase 14 · 01 (Agent Loop), Phase 14 · 13 (LangGraph)
**Thời gian:** ~45 phút

## Mục Tiêu Học Tập

- Xác định các mục tiêu hiệu năng của Agno và khi nào chúng thật sự quan trọng.
- Gọi tên ba primitive của Mastra, Agents, Tools, Workflows, cùng các server adapter được hỗ trợ.
- Giải thích vì sao một FastAPI backend không lưu trạng thái, phạm vi theo session, là hướng đi production được khuyến nghị cho Agno.
- Chọn giữa Agno và Mastra cho một stack cụ thể (Python-first hay TypeScript-first).

## Vấn Đề

LangGraph, AutoGen, CrewAI đều là các framework nặng nề. Những đội ngũ chỉ muốn "chỉ cần agent loop, chạy nhanh, trong runtime của tôi" thường tìm đến Agno (Python) hoặc Mastra (TypeScript). Cả hai đều đánh đổi một phần các primitive do framework sở hữu để lấy tốc độ thô và sự khớp nối chặt chẽ hơn với stack xung quanh.

## Khái Niệm

### Agno

- Runtime Python, trước đây có tên Phi-data.
- "Không graph, không chain, không pattern rối rắm, chỉ là Python thuần."
- Các mục tiêu hiệu năng theo tài liệu chính thức: khởi tạo agent ~2μs, ~3.75 KiB bộ nhớ mỗi agent, hỗ trợ ~23 model provider.
- Hướng đi production: FastAPI backend không lưu trạng thái, phạm vi theo session. Mỗi request khởi tạo một agent hoàn toàn mới; trạng thái session được lưu trong DB.
- Hỗ trợ multimodal (text, image, audio, video, file) và agentic RAG ngay từ gốc (native).

Các mục tiêu tốc độ này thật sự có ý nghĩa khi bạn có hàng nghìn agent sống ngắn mỗi giây (chat fan-in, evaluation pipeline). Chúng ít quan trọng hơn khi một agent chạy liên tục trong 10 phút.

### Mastra

- TypeScript, xây trên Vercel AI SDK.
- Ba primitive: **Agents**, **Tools** (định kiểu bằng Zod), **Workflows**.
- Unified Model Router, hơn 3.300 model trên 94 provider (tính đến tháng 3/2026).
- Composite storage: memory, workflow, observability mỗi thứ có thể trỏ tới một backend khác nhau; ClickHouse được khuyến nghị cho observability ở quy mô lớn.
- Apache 2.0, riêng các thư mục `ee/` nằm dưới giấy phép enterprise dạng source-available.
- Server adapter cho Express, Hono, Fastify, Koa; tích hợp hạng nhất (first-class) với Next.js và Astro.
- Đi kèm Mastra Studio (localhost:4111) để debug.
- Hơn 22 nghìn GitHub star, hơn 300 nghìn lượt tải npm mỗi tuần ở phiên bản 1.0 (tháng 1/2026).

### Định Vị

Không framework nào trong hai cái này cố gắng trở thành LangGraph. Chúng cạnh tranh nhau ở các điểm sau:

- **Sự phù hợp về ngôn ngữ.** Agno dành cho đội ngũ Python-first; Mastra dành cho đội ngũ TypeScript-first.
- **Trải nghiệm vận hành runtime (runtime ergonomics).** Agno gần như không có overhead; Mastra tích hợp sâu vào hệ sinh thái Vercel.
- **Observability.** Cả hai đều tích hợp với Langfuse/Phoenix/Opik (Bài 24), nhưng Mastra Studio là công cụ first-party.

### Khi nào nên chọn cái nào

- **Agno**, backend Python, nhiều agent sống ngắn, yêu cầu hiệu năng cao, đội ngũ dùng FastAPI.
- **Mastra**, backend TypeScript, deploy trên Next.js / Vercel, cần unified routing cho nhiều model provider, tool định kiểu bằng Zod.
- **LangGraph** (Bài 13), khi trạng thái bền vững (durable state) và lập luận theo graph tường minh quan trọng hơn tốc độ thô.
- **OpenAI / Claude Agent SDK**, khi bạn muốn dùng hình hài sản phẩm hoá (productized shape) do chính provider cung cấp (Bài 16-17).

### Những sai lầm thường gặp với pattern này

- **Chạy theo hiệu năng chỉ vì hiệu năng.** Chọn Agno vì con số "2μs" nghe có vẻ ấn tượng, trong khi workload thực tế chỉ là một lệnh gọi agent chậm mỗi request. Overhead không phải là điểm nghẽn ở đây.
- **Khoá chặt vào hệ sinh thái (ecosystem lock-in).** Việc Mastra tích hợp đậm chất Vercel là điểm cộng khi bạn deploy trên Vercel, nhưng lại là điểm trừ ở nơi khác.
- **Nhầm lẫn về giấy phép enterprise.** Các thư mục `ee/` của Mastra là source-available, không phải Apache 2.0. Hãy đọc kỹ giấy phép nếu bạn định fork.

## Thực Hành

Bài học này chủ yếu mang tính so sánh, không một code artifact đơn lẻ nào có thể làm nổi bật công bằng cả hai framework. Xem `code/main.py` để thấy một ví dụ nhỏ đặt song song: cùng một luồng "chạy agent, stream output, lưu session" được cài đặt hai lần, một lần theo phong cách Agno, một lần theo phong cách Mastra.

Chạy thử:

```
python3 code/main.py
```

Hai luồng thực thi (trace) khác nhau về cấu trúc nhưng tương đương nhau về chức năng.

## Ứng Dụng

- **Agno**, backend Python cần tốc độ và hình hài FastAPI.
- **Mastra**, backend TypeScript cần nhiều provider và các primitive workflow.
- Cả hai đều đi kèm hook observability first-party. Cả hai đều tích hợp với Langfuse.

## Triển Khai

`outputs/skill-runtime-picker.md` giúp chọn giữa Agno, Mastra, LangGraph, hoặc một provider SDK dựa trên stack, ngân sách độ trễ (latency budget), và hình thái vận hành.

## Bài Tập

1. Đọc tài liệu của Agno. Chuyển (port) ReAct loop viết bằng stdlib (Bài 01) sang Agno. Phần nào đã biến mất? Phần nào vẫn còn giữ lại?
2. Đọc tài liệu của Mastra. Chuyển cùng loop đó sang Mastra. Việc định kiểu tool đã thay đổi thế nào (Zod so với không dùng gì)?
3. Đo benchmark: đo độ trễ khởi tạo agent trên stack của bạn. Con số 2μs của Agno có thật sự quan trọng với workload của bạn không?
4. Thiết kế một kế hoạch di chuyển (migration): nếu bạn đang chạy CrewAI bằng Python, điều gì sẽ hỏng nếu chuyển sang Agno?
5. Đọc các điều khoản giấy phép `ee/` của Mastra. Những ràng buộc nào sẽ ảnh hưởng tới một bản fork mã nguồn mở?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Agno | "Agent Python siêu nhanh" | Runtime agent không lưu trạng thái, phạm vi theo session |
| Mastra | "Agent TypeScript trên nền Vercel AI SDK" | Agents + Tools + Workflows + Model Router |
| Unified Model Router | "Truy cập đa provider" | Một client duy nhất cho hơn 3.300 model trên 94 provider |
| Composite storage | "Nhiều backend" | Memory/workflow/observability mỗi thứ lưu ở một store riêng |
| Mastra Studio | "Trình debug cục bộ" | Giao diện tại localhost:4111 để soi (introspect) agent |
| Source-available | "Không phải OSS" | Giấy phép cho phép đọc source code nhưng hạn chế mục đích thương mại |

## Đọc Thêm

- [Tài liệu Agno Agent Framework](https://www.agno.com/agent-framework), các mục tiêu hiệu năng, tích hợp FastAPI
- [Tài liệu Mastra](https://mastra.ai/docs), các primitive, server adapter, Model Router
- [Tổng quan LangGraph](https://docs.langchain.com/oss/python/langgraph/overview), giải pháp thay thế theo hướng stateful-graph
- [Comet Opik](https://www.comet.com/site/products/opik/), các so sánh về observability được các tích hợp của Mastra trích dẫn
