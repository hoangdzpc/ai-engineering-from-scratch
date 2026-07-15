# Generative Agents và Emergent Simulation (Mô phỏng hành vi nổi sinh)

> Park et al. 2023 (UIST '23, arXiv:2304.03442) đã dựng nên **Smallville**, một sandbox gồm 25 agent, với kiến trúc ba phần: **memory stream** (nhật ký ngôn ngữ tự nhiên), **reflection** (những tổng hợp cấp cao mà agent tự sinh ra về chính dòng ký ức của nó), và **plan** (hành vi ở cấp ngày, sau đó chia nhỏ thành sub-plan). Kết quả nổi bật nhất là sự "nổi sinh" (emergence) của bữa tiệc Valentine: một agent được gieo mầm ý định "muốn tổ chức tiệc Valentine", không có kịch bản nào thêm, đã tạo ra lời mời lan truyền khắp quần thể, phối hợp thời gian, và bữa tiệc thực sự diễn ra, xuất phát từ 24 agent ban đầu hoàn toàn không biết gì về nó. Các thí nghiệm ablation cho thấy cả ba thành phần đều cần thiết để đạt độ tin cậy hành vi (believability). Các lỗi được ghi nhận là các lỗi vi phạm chuẩn mực không gian (bước vào cửa hàng đã đóng cửa, dùng chung nhà vệ sinh một người). Đây là kiến trúc tham chiếu cho các mô phỏng agent và đánh giá xã hội đa agent năm 2026.

**Loại:** Học + Xây dựng
**Ngôn ngữ:** Python (stdlib)
**Điều kiện tiên quyết:** Phase 16 · 04 (Primitive Model), Phase 16 · 13 (Shared Memory)
**Thời gian:** ~75 phút

## Vấn đề

Phần lớn hệ thống multi-agent hiện nay là các nhóm được kịch bản hóa chặt chẽ: planner lên kế hoạch, coder viết code, reviewer review. Cách này phù hợp với các tác vụ được định nghĩa rõ ràng. Nhưng nó không nắm bắt được hành vi nổi sinh, không kịch bản, xuất hiện khi agent có ký ức, ưu tiên riêng, và một thế giới mở. Nghiên cứu, mô phỏng xã hội, và ngày càng nhiều AI trong game đều cần dạng thứ hai này.

Kiến trúc Smallville là chuẩn mực cho dạng này. Trước Park 2023, các mô phỏng agent tốt nhất cũng chỉ là những kẻ theo kịch bản hời hợt; sau đó, mô hình này trở thành mặc định cho generative agent trong thế giới mở. Nếu bạn xây dựng một mô phỏng agent vào năm 2026, hoặc bạn đang dùng ba thành phần của Smallville, hoặc bạn phải giải thích rõ vì sao không dùng.

## Khái niệm

### Ba thành phần cốt lõi

**Memory stream.** Một nhật ký chỉ được nối thêm (append-only) gồm các quan sát (observation), hành động (action), phản tư (reflection), và kế hoạch (plan). Mỗi mục có một timestamp, một loại (type), một mô tả (bằng ngôn ngữ tự nhiên), và các metadata suy ra: **recency** (độ mới), **importance** (mức độ quan trọng, agent tự chấm điểm 1-10), và **relevance** (độ liên quan, cosine similarity với truy vấn hiện tại).

```
[2026-02-14 09:12:03] observation: Isabella Rodriguez asked me if I like jazz
[2026-02-14 09:14:22] reflection:   I enjoy long conversations about music
[2026-02-14 10:05:00] plan:         Attend Isabella's Valentine's Day party tonight
```

Việc truy xuất ký ức (memory retrieval) kết hợp ba điểm số này: `score = w_recency * e^(-decay * age) + w_importance * importance + w_relevance * cos_sim`. Top-k mục có điểm cao nhất sẽ được đưa vào prompt hiện tại.

**Reflection.** Định kỳ (sau mỗi N ký ức hoặc khi có sự kiện quan trọng), agent tạo ra các tổng hợp bậc cao hơn từ các ký ức gần đây. Các mục reflection này được đưa ngược lại vào memory stream và có thể được truy xuất như bất kỳ ký ức nào khác. Đây chính là cách agent xây dựng "sự thấu hiểu" (understanding), tương đương với niềm tin dài hạn (long-term belief) trong kiến trúc này.

**Plan.** Phân rã từ trên xuống (top-down decomposition). Trước tiên là kế hoạch cấp ngày ở dạng khái quát ("đi làm, ăn tối với Klaus"). Sau đó là kế hoạch cấp giờ. Rồi đến kế hoạch cấp hành động. Các plan có thể được chỉnh sửa lại (revisable): khi một quan sát mâu thuẫn với plan, agent sẽ lập lại kế hoạch cho đoạn bị ảnh hưởng.

### Vì sao cả ba thành phần đều quan trọng (ablation)

Park et al. đã chạy các thí nghiệm ablation, loại bỏ lần lượt observation, reflection, và plan. Mỗi lần loại bỏ đều làm giảm believability:

- Không có **observation**, agent bỏ lỡ ngữ cảnh và hành động dựa trên niềm tin đã lỗi thời.
- Không có **reflection**, agent không thể hình thành niềm tin bậc cao hơn; các tương tác vẫn hời hợt.
- Không có **plan**, hành vi trở thành nhiễu phản ứng (reactive noise); mục tiêu tan biến dần.

Điểm believability do người đánh giá chấm cao nhất khi có đủ cả ba thành phần; bỏ bất kỳ thành phần nào cũng gây ra sự suy giảm có thể đo được.

### Sự nổi sinh của bữa tiệc Valentine

Một agent, Isabella Rodriguez, được gieo mầm mục tiêu "muốn tổ chức tiệc Valentine tại Hobbs Cafe vào ngày 14/2 lúc 5 giờ chiều." 24 agent còn lại không nhận được mầm mục tiêu nào tương tự. Qua các ngày mô phỏng:

1. Plan của Isabella bao gồm việc mời mọi người.
2. Mỗi lời mời trở thành một observation trong memory stream của người hàng xóm.
3. Reflection của người hàng xóm đó sinh ra niềm tin: "Isabella đang tổ chức tiệc."
4. Plan của người hàng xóm đó tích hợp thêm "tham dự tiệc vào ngày 14/2."
5. Người hàng xóm kể lại cho những người hàng xóm khác. Lời mời lan truyền mà không cần điều phối trung tâm.
6. Đến 5 giờ chiều ngày 14/2, nhiều agent hội tụ về Hobbs Cafe.

Đây là "nổi sinh" (emergence) theo đúng nghĩa kỹ thuật: hành vi ở cấp hệ thống (một bữa tiệc) xuất hiện từ các tương tác cục bộ (lời mời song phương + việc lập kế hoạch cá nhân) mà không cần một bộ điều phối trung tâm.

### Các kiểu lỗi đã được ghi nhận

Park et al. đã ghi nhận rõ ràng:

- **Lỗi vi phạm chuẩn mực không gian.** Agent bước vào các cửa hàng đã đóng cửa. Agent cố dùng chung một nhà vệ sinh một người. Agent ăn uống ở những phòng không dành cho việc ăn uống. Mô hình không thể tự suy ra các chuẩn mực xã hội, vật lý chỉ từ môi trường.
- **Tràn ký ức (memory overflow).** Các lần chạy mô phỏng sâu (deep simulation) khiến chi phí truy xuất ký ức tăng dần. Biện pháp khắc phục thực tế: nén ký ức định kỳ (tóm tắt rồi cắt bớt) và giảm dần (decay) độ ưu tiên của các mục có importance thấp.
- **Ảo giác trong reflection.** Reflection có thể tự bịa ra các mối quan hệ không hề tồn tại trong memory stream. Cách giảm thiểu: đưa id của các ký ức nguồn vào prompt reflection và xác minh lại tại thời điểm truy xuất.

Đây đều là các kiểu lỗi liên quan trực tiếp đến production: bất kỳ mô phỏng agent nào năm 2026 cũng thừa hưởng chúng.

### Các quy tắc triển khai ba thành phần

1. **Memory chỉ được nối thêm (append-only).** Không bao giờ sửa đổi một mục ký ức đã ghi. Các sửa chữa phải là mục mới.
2. **Điểm importance rẻ để tính.** Gọi LLM để chấm điểm importance 1-10 tại thời điểm ghi. Cache điểm số đó lại.
3. **Retrieval là xếp hạng, không phải lọc cứng.** Lấy top-k theo điểm kết hợp; không dùng bộ lọc cứng (vì sẽ làm mất ngữ cảnh).
4. **Reflection chạy định kỳ.** Kích hoạt khi tổng importance của các ký ức chưa xử lý vượt ngưỡng (ví dụ 150).
5. **Plan có thể chỉnh sửa lại.** Khi một observation mới mâu thuẫn với plan, chỉ tái sinh đoạn bị ảnh hưởng, không tái sinh toàn bộ plan.

### Generative agent vượt ra ngoài Smallville

Các nghiên cứu tiếp nối trong giai đoạn 2024-2026 mở rộng kiến trúc này:

- **Mô phỏng xã hội đa agent cho chính sách / nghiên cứu thị trường.** Các quần thể kiểu Smallville mô phỏng hành vi người dùng phản ứng với tính năng mới. Nhanh hơn A/B test; nhưng độ chính xác vẫn còn gây tranh cãi.
- **AI cho NPC trong game.** Các game RPG dùng Smallville agent tạo ra cốt truyện nổi sinh thay vì nhiệm vụ được kịch bản sẵn.
- **Benchmark đánh giá generative agent.** Thay vì đo độ chính xác tác vụ, thước đo trở thành believability cộng với sự nhất quán của hành vi qua các lần chạy dài.

Kiến trúc này là điểm tham chiếu chuẩn. Các phần mở rộng có thể thay đổi từng thành phần (vector store cho memory, retrieval-augmented reflection, plan kiểu neurosymbolic) nhưng vẫn giữ cấu trúc ba phần cốt lõi.

### Vì sao điều này quan trọng với kỹ thuật multi-agent

Smallville là bằng chứng cho thấy sự nổi sinh (emergence) trong multi-agent là điều "rẻ" để đạt được khi các thành phần được thiết kế đúng. Kiến trúc này giờ đã được tái lập trên các mô hình mã nguồn mở (các LLM nhỏ hơn mất believability một cách mượt mà, không đột ngột). Bất kỳ hệ thống production nào cần **hành vi xã hội nổi sinh** đều dùng dạng kiến trúc này. Bất kỳ hệ thống nào cần **thực thi tác vụ chặt chẽ** thì dùng các pattern supervisor / roles / primitives đã đề cập ở phần trước của phase này.

## Xây dựng nó

`code/main.py` triển khai ba thành phần bằng Python stdlib với các chính sách agent được kịch bản sẵn (không dùng LLM thật). Bản demo tái hiện sự nổi sinh của bữa tiệc Valentine ở quy mô thu nhỏ:

- `MemoryStream`, nhật ký chỉ nối thêm với khả năng truy xuất theo recency/importance/relevance.
- `reflect(stream)`, hàm reflection được kịch bản sẵn dựa trên các ký ức gần đây có importance cao.
- `plan(agent_state)`, kế hoạch cấp ngày và cấp giờ dựa trên niềm tin hiện tại.
- Kịch bản: 5 agent. Agent 1 bắt đầu với "tổ chức tiệc lúc 5 giờ chiều." Qua các tick mô phỏng, lời mời lan truyền và các agent hội tụ lại.

Chạy:

```
python3 code/main.py
```

Kết quả mong đợi: một bản trace theo từng tick. Đến tick cuối cùng, ít nhất 3 trong 5 agent thể hiện bữa tiệc trong plan của mình, và họ hội tụ tại địa điểm tổ chức tiệc. Chỉ một mầm mục tiêu duy nhất đã tạo ra sự tụ họp phối hợp mà không cần bất kỳ bộ điều phối nào.

## Sử dụng nó

`outputs/skill-simulation-designer.md` thiết kế một mô phỏng generative-agent: số lượng agent, schema của memory, tần suất reflection, độ dài (horizon) của plan, và metric đánh giá.

## Đưa vào production

Các quy tắc cho mô phỏng production:

- **Memory chính là database.** Chọn một kho lưu trữ thật (vector DB, Postgres) khi mở rộng quy mô. In-memory stdlib chỉ dùng cho prototype.
- **Ghi log lại retrieval trace.** Với mỗi hành động, ghi log top-k ký ức đã dẫn đến nó. Đây chính là khả năng debug của bạn.
- **Định ngân sách token trên mỗi agent.** Mỗi lượt retrieve + reflect + plan của một agent tại một tick là O(k) lệnh gọi LLM. N agent nhân T tick nhân số lệnh gọi mỗi tick có thể vượt xa ngân sách của bạn.
- **Nén memory định kỳ.** Tóm tắt rồi cắt bớt các mục có importance thấp. Chính sách retention là một quyết định thiết kế, không phải một chi tiết nhỏ nhặt.
- **Phát hiện vi phạm chuẩn mực không gian / xã hội** một cách tường minh. Kiến trúc này không tự học được các chuẩn mực đó.

## Bài tập

1. Chạy `code/main.py`. Xác nhận có 3+ agent hội tụ tại bữa tiệc. Tăng số agent lên 10, liệu sự nổi sinh có còn xảy ra không?
2. Bỏ bước reflection. Hành vi khi đó trông như thế nào? Đối chiếu với phát hiện ablation trong Park 2023.
3. Đưa vào một mục tiêu cạnh tranh được gieo sẵn ("Klaus muốn tổ chức một buổi nói chuyện nghiên cứu lúc 5 giờ chiều"). Các agent có tách ra không, hay một mục tiêu sẽ áp đảo? Điều gì quyết định kết quả đó?
4. Thêm ràng buộc không gian: Hobbs Cafe chỉ chứa tối đa 4 agent. Mô phỏng có xử lý tình trạng tràn (overflow) một cách hợp lý không, hay rơi vào kiểu lỗi "nhà vệ sinh một người"?
5. Đọc Park et al. (arXiv:2304.03442) mục 6 (các thí nghiệm về hành vi nổi sinh). Xác định một hành vi không thể tái hiện được trong bản thu nhỏ của bạn. Bạn cần cải tiến thành phần nào trong kiến trúc để làm được điều đó?

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Memory stream | "Nhật ký của agent" | Nhật ký chỉ nối thêm gồm observation, action, reflection, plan. |
| Recency | "Ký ức này mới cỡ nào" | Điểm số giảm dần theo hàm mũ (exponential-decay) theo tuổi của ký ức. |
| Importance | "Agent quan tâm đến việc này nhiều cỡ nào" | Tự chấm điểm 1-10 tại thời điểm ghi. Được cache lại. |
| Relevance | "Liên quan đến truy vấn hiện tại đến đâu" | Cosine similarity (dựa trên embedding). |
| Reflection | "Niềm tin bậc cao hơn" | Tổng hợp được sinh ra từ các ký ức gần đây, được đưa trở lại thành một ký ức mới. |
| Plan | "Phân rã cấp ngày/giờ/hành động" | Cây kế hoạch từ trên xuống. Có thể chỉnh sửa lại khi observation mâu thuẫn. |
| Smallville | "Sandbox của Park 2023" | Mô phỏng 25 agent đã tạo ra sự nổi sinh của bữa tiệc Valentine. |
| Believability | "Metric chất lượng" | Điểm số do người đánh giá chấm, cho biết hành vi có giống một agent đáng tin hay không. |

## Đọc thêm

- [Park et al. — Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442), kiến trúc tham chiếu
- [UIST '23 paper page](https://dl.acm.org/doi/10.1145/3586183.3606763), nơi công bố bài báo
- [Smallville code release](https://github.com/joonspk-research/generative_agents), bản triển khai Python tham chiếu
- [Hayes-Roth 1985 — A Blackboard Architecture for Control](https://www.sciencedirect.com/science/article/abs/pii/0004370285900639), công trình đi trước về agent có structured-memory
