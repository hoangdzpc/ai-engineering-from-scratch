# Kiến trúc Parallel / Swarm / Networked

> Đối lập với supervisor: không có bộ điều phối trung tâm. Các agent đọc một shared event bus, tự nhận việc một cách bất đồng bộ, rồi ghi kết quả trở lại. LangGraph hỗ trợ hẳn "Swarm Architecture" cho các môi trường phi tập trung, biến động. Matrix (arXiv:2511.21686) biểu diễn cả control flow lẫn data flow dưới dạng các message được serialize và truyền qua các distributed queue để loại bỏ nút thắt cổ chai của orchestrator. Sự đánh đổi ở đây là rõ ràng: tính determinism và khả năng truy vết đổi lấy khả năng scale. Swarm phù hợp với những tác vụ có nhiều bài toán con độc lập; nó không phù hợp với các tác vụ cần một kế hoạch nhất quán duy nhất.

**Loại:** Learn + Build
**Ngôn ngữ:** Python (stdlib, `threading`, `queue`)
**Yêu cầu trước:** Phase 16 · 05 (Supervisor Pattern), Phase 16 · 04 (Primitive Model)
**Thời gian:** ~75 phút

## Vấn đề

Supervisor scale tốt với vài worker. Còn hàng trăm worker thì sao? Chính supervisor sẽ trở thành nút thắt cổ chai: mọi quyết định về việc ai làm gì đều phải đi qua một agent duy nhất. Chỉ cần một bước plan chậm là cả hệ thống bị đình trệ.

Kiến trúc swarm đảo ngược cách thiết kế này. Thay vì có một planner trung tâm phân phối công việc, các worker tự lấy việc từ một shared queue. Việc "điều phối" được tích hợp sẵn vào ngữ nghĩa của event bus. Không có orchestrator; hệ thống scale được đến đâu là do queue quyết định.

## Khái niệm

### Hình dạng của nó

```
                ┌──── shared queue ────┐
                │                      │
       ┌────────┼────────┐  ◄──────┬───┘
       ▼        ▼        ▼         │
     Worker  Worker  Worker   Worker
      A       B       C        D
       │        │        │         │
       └────────┴────────┴─────────┘
                 │
                 ▼
            results pool
```

Không có orchestrator. Mỗi worker cứ lặp lại: lấy một task, xử lý, ghi kết quả (và tuỳ chọn enqueue thêm các task tiếp theo).

### Khi nào swarm phù hợp

- **Nhiều task độc lập.** Scraping, transforming, classifying. Các task không phụ thuộc lẫn nhau.
- **Công việc có thời lượng biến động.** Nếu một số task mất 100ms còn số khác mất 10s, swarm tự động cân bằng tải, các worker rảnh sẽ lấy job tiếp theo. Supervisor thì phải dự đoán trước thời lượng.
- **Ưu tiên throughput hơn determinism.** Bạn quan tâm đến tổng thời gian hoàn thành, không phải thứ tự thực thi nghiêm ngặt.

### Khi nào swarm thất bại

- **Workflow có thứ tự.** Nếu bước 3 cần kết quả của bước 2, swarm có nguy cơ để bước 3 chạy trước khi bước 2 hoàn tất.
- **Task cần kế hoạch toàn cục.** Các câu hỏi nghiên cứu phức tạp cần một planner. Một swarm các researcher chỉ tạo ra các sự kiện độc lập, không phải một báo cáo mạch lạc.
- **Debug.** Không có log trung tâm, công việc lại bất đồng bộ, nên việc tái hiện một bug rất tốn kém.

### Matrix (arXiv:2511.21686)

Matrix là paper năm 2025 đẩy ý tưởng swarm đến kết luận tự nhiên của nó: cả control flow lẫn data flow đều là các message được serialize trên các distributed queue. Không có bộ điều phối trung tâm. Fault tolerance đến từ tính bền vững (durability) của message. Khả năng scale là vấn đề của message broker, không phải của hệ thống.

Đóng góp của paper: một mô hình lập trình mà việc điều phối multi-agent trở thành câu hỏi "agent này subscribe vào message topic nào?" thay vì "supervisor sẽ chọn agent nào tiếp theo?". Điều này khiến hệ thống trông giống một pub/sub event mesh.

### Swarm Architecture của LangGraph

Tài liệu LangGraph năm 2025 mô tả rõ ràng "Swarm Architecture" là một trong các pattern multi-agent: các agent là node, nhưng các edge tạo thành một directed graph có chu trình (cycle), và bất kỳ node nào cũng có thể được kích hoạt từ pool. Một worker tự chọn việc trong số các việc khả dụng dựa trên điều kiện, chứ không phải do supervisor gán.

### Failure mode: starvation và hot-spotting

Nếu tất cả worker đều lấy task nhanh nhất hiện có, các task chạy lâu sẽ không bao giờ được nhận cho đến khi chúng là những task duy nhất còn lại. Đây là hiện tượng queue starvation kinh điển.

Cách giảm thiểu:
- Priority queue với aging tường minh (tăng độ ưu tiên theo thời gian chờ).
- Chuyên môn hoá worker: một số worker chỉ nhận các task "dài".
- Back-pressure: giới hạn số lượng task nhanh được đưa vào queue.

### Mối liên hệ với content-based routing

Swarm kết hợp tự nhiên với content-based routing (Bài 22). Thay vì dùng một queue chung chung, hãy tạo một queue riêng cho từng loại message. Các worker chuyên biệt chỉ subscribe vào loại của mình. Đây chính là nền tảng cho các kiến trúc message-bus có thể scale đến hàng nghìn agent.

## Thực hành xây dựng

`code/main.py` triển khai một swarm gồm 4 worker thread cùng lấy việc từ một `queue.Queue` dùng chung. Các task có thời lượng biến động (một số nhanh, một số chậm). Bản demo so sánh:

- **Baseline tuần tự:** một worker xử lý tất cả task lần lượt.
- **Gán cố định (fixed assignment):** mỗi task được gán sẵn cho một worker cụ thể (kiểu supervisor).
- **Swarm:** các worker tự lấy việc từ một queue dùng chung.

Swarm tự động cân bằng tải; còn gán cố định khiến các worker nhanh phải ngồi rảnh khi task được gán cho chúng lại là task chậm.

Chạy:

```
python3 code/main.py
```

Kết quả in ra số lượng task mỗi worker xử lý (swarm phân phối không đều nhưng tối ưu) cùng thời gian thực thi (wall-clock).

## Áp dụng thực tế

`outputs/skill-swarm-fit.md` đánh giá xem một task nên dùng swarm hay supervisor. Đầu vào: tính độc lập của task, độ biến động về thời lượng, yêu cầu về thứ tự, nhu cầu debug được.

## Đưa vào sản phẩm

Checklist:

- **Priority queue có aging.** Ngăn tình trạng starvation với các task dài.
- **Worker phải idempotent.** Một task có thể bị lấy nhiều hơn một lần nếu worker crash giữa chừng. Worker phải idempotent.
- **Durable queue.** Dùng Kafka, Redis Streams, hoặc một queue có backend database cho production. `queue.Queue` chỉ tồn tại trong bộ nhớ (in-memory).
- **Observability trên từng task.** Mỗi task có một trace ID; mỗi worker log lại thời điểm bắt đầu/kết thúc kèm trace ID đó.
- **Back-pressure.** Nếu queue phình to nhanh hơn tốc độ worker xử lý, hãy làm chậm producer lại.

## Bài tập

1. Chạy `code/main.py`. Swarm nhanh hơn cách chạy tuần tự bao nhiêu trên workload có thời lượng biến động? Nhanh hơn gán cố định bao nhiêu?
2. Thêm một biến thể priority queue (dùng `queue.PriorityQueue`). Gán priority theo trường "importance" của task. Quan sát xem các task priority thấp có bao giờ bị starvation dưới tải liên tục hay không.
3. Xây dựng một bộ phát hiện hot-spot: ghi log khi một worker xử lý nhiều gấp 3 lần số task so với worker chậm nhất. Điều đó nói lên điều gì về phân bố thời lượng của các task?
4. Đọc abstract và Section 3 của paper Matrix (arXiv:2511.21686). Xác định một đánh đổi cụ thể mà Matrix chấp nhận (lợi ích về khả năng scale) và một điều nó phải hy sinh (khả năng truy vết, tính determinism).
5. Chuyển đổi demo swarm để dùng một `queue.Queue` chứa các tuple (task_type, payload), với các worker chỉ subscribe vào những loại cụ thể. Những quy tắc routing nào là hợp lý khi các task không đồng nhất (heterogeneous)?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Swarm architecture | "Các agent phi tập trung" | Các worker tự lấy việc từ shared queue; không có bộ điều phối trung tâm. |
| Event bus | "Các agent subscribe vào topic" | Message broker định tuyến task đến worker theo loại hoặc nội dung. |
| Starvation | "Task không bao giờ chạy" | Task priority thấp không bao giờ được nhận vì các công việc priority cao hơn liên tục đến. |
| Hot-spotting | "Một worker bị ngập việc" | Mất cân bằng tải khi một worker nhận phần lớn task. |
| Back-pressure | "Làm chậm producer lại" | Cơ chế báo hiệu ngược lên phía trên để dừng sản xuất khi queue đầy. |
| Idempotent worker | "Chạy lại vẫn an toàn" | Một task xử lý hai lần vẫn cho ra cùng một kết quả. Bắt buộc phải có vì worker có thể crash giữa chừng. |
| Durable queue | "Sống sót qua crash" | Queue được lưu trên đĩa hoặc lưu trữ có replicate; task không bị mất khi worker crash. |
| Matrix framework | "Swarm message-passing đầy đủ" | Cả data flow lẫn control flow đều là các message được serialize trên các distributed queue. |

## Đọc thêm

- [LangGraph workflows and agents — Swarm Architecture](https://docs.langchain.com/oss/python/langgraph/workflows-agents) — hỗ trợ swarm tường minh
- [Matrix — A Decentralized Framework for Multi-Agent Systems](https://arxiv.org/abs/2511.21686) — swarm message-passing đầy đủ
- [Anthropic engineering — why supervisor not swarm in Research](https://www.anthropic.com/engineering/multi-agent-research-system) — lý do một hệ thống production cụ thể chọn supervisor thay vì swarm
- [AutoGen v0.4 actor-model docs](https://microsoft.github.io/autogen/stable/) — bản viết lại theo hướng event-driven actor, gần với swarm hơn so với GroupChat của v0.2
