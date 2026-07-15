# Voting, Self-Consistency, và Debate Topology

> Kỹ thuật aggregation rẻ nhất: sample N agent độc lập, rồi majority-vote. Self-consistency của Wang et al. 2022 làm điều này bằng cách sample một model duy nhất N lần. Multi-agent mở rộng ý tưởng đó bằng cách dùng agent **heterogeneous** (không đồng nhất) để thoát khỏi tình trạng monoculture, tức là dùng model khác nhau, prompt khác nhau, temperature khác nhau, context khác nhau. Ngoài majority vote, debate topology cũng quan trọng không kém: MultiAgentBench (arXiv:2503.01935, ACL 2025) đánh giá các cách phối hợp star / chain / tree / graph và phát hiện **graph là tốt nhất cho research**, nhưng đi kèm một "coordination tax" (thuế phối hợp) khi vượt quá khoảng 4 agent. AgentVerse (ICLR 2024) ghi nhận hai hành vi nổi lên (emergent) là volunteer behavior và conformity behavior, và conformity vừa là một tính năng (giúp đạt đồng thuận) vừa là một rủi ro (groupthink, Lesson 24). Bài học này vẽ bản đồ không gian topology, xây dựng từng biến thể, và đo lường coordination tax.

**Loại:** Học + Xây dựng
**Ngôn ngữ:** Python (stdlib)
**Kiến thức cần trước:** Phase 16 · 07 (Society of Mind and Debate), Phase 16 · 14 (Consensus and BFT)
**Thời gian:** ~75 phút

## Vấn đề

Debate có thể cải thiện độ chính xác (Du et al., arXiv:2305.14325). Nhưng nó cũng có thể làm giảm độ chính xác. Việc debate có giúp ích hay không phụ thuộc vào bốn lựa chọn cấu trúc:

1. Ai nói chuyện với ai (topology).
2. Bao nhiêu vòng (Du 2023: cả số vòng lẫn số agent đều có ảnh hưởng độc lập).
3. Các agent có heterogeneous hay không (base model khác nhau giúp phá vỡ monoculture).
4. Có một tiếng nói adversarial (đối lập) hay không (steel-manning so với straw-manning).

Nhiều team gắn "chạy 5 agent rồi vote" vào một task và kết quả lại tệ hơn so với dùng một agent duy nhất. Những thất bại này không ngẫu nhiên. Chúng bám theo topology và mức độ heterogeneity. Bài học này chính là bản đồ topology đó.

## Khái niệm

### Self-consistency, baseline single-model

Wang et al. 2022 ("Self-Consistency Improves Chain of Thought Reasoning") sample cùng một model N lần ở temperature > 0 rồi majority-vote trên các câu trả lời theo từng reasoning path. Kết quả trên GSM8K: cải thiện đáng kể khi dùng N=40 sample so với một lần greedy decode duy nhất. Self-consistency chính là tiền thân single-agent của multi-agent voting.

Giới hạn: self-consistency chỉ dùng một base model. Lỗi bị tương quan (correlated) ngay từ cấu trúc. Nếu model có một bias hệ thống, tất cả N sample đều chia sẻ bias đó.

### Multi-agent vote, phần mở rộng heterogeneous

Thay N sample bằng N agent *khác nhau*. Base model khác nhau (Claude, GPT, Llama), prompt khác nhau, quyền truy cập tool khác nhau. Lợi ích: lỗi không tương quan (uncorrelated). Chi phí: các agent khác nhau có giá khác nhau; việc phối hợp chúng lại phát sinh overhead.

Tên gọi chuẩn năm 2026 cho debate heterogeneous là **A-HMAD**, viết tắt của Adversarial Heterogeneous Multi-Agent Debate. Thuật ngữ này chưa được áp dụng phổ biến, nhưng nhiều paper dùng nó để chỉ "các model khác nhau debate với nhau, giúp giảm lỗi tương quan do monoculture collapse."

### Bốn loại topology

```
star                chain               tree                graph

    ┌─A─┐           A─B─C─D         ┌──A──┐              A───B
    │   │                           │     │              │ × │
    B   C                           B     C              D───C
    │   │                          / \   / \
    D   E                         D   E F   G           (fully connected)
```

Star: một hub duy nhất, tất cả các agent khác chỉ nói chuyện với hub. Tương đương supervisor-worker nhưng không có kênh phản hồi ngược.
Chain: tuyến tính, mỗi agent chỉ thấy output của agent trước đó. Giống một pipeline.
Tree: phân cấp, được dùng bởi các hệ thống agent phân cấp (Lesson 06).
Graph: any-to-any (bất kỳ ai cũng có thể nói chuyện với bất kỳ ai). Bao gồm cả clique kết nối đầy đủ lẫn các DAG tùy ý.

### Coordination tax (theo MultiAgentBench)

MultiAgentBench (MARBLE, ACL 2025, arXiv:2503.01935) benchmark star, chain, tree, graph trên một bộ task gồm research, coding, và planning. Các kết quả đo được chính:

- Topology **graph** thắng trên các task research. Thông tin lưu chuyển any-to-any, các agent có thể phản biện lẫn nhau.
- **Star** thắng trên các task factual cần trả lời nhanh. Hub lọc và tổng hợp thông tin.
- **Chain** thắng trên các pipeline theo từng bước (staged refinement).
- **Coordination tax** xuất hiện khi vượt quá khoảng 4 agent trong topology graph. Wall-clock time và chi phí token tăng nhanh hơn chất lượng.

Ngưỡng trần 4 agent này mang tính thực nghiệm, không phải một quy luật nền tảng. Nó phản ánh năng lực context của LLM năm 2026: context của mỗi agent bị lấp đầy bởi output của các agent khác, và giá trị biên của việc thêm agent thứ N+1 giảm dần một khi mọi người đều thấy được nhau.

### Multi-Agent Debate Strategies ("Should we be going MAD?")

arXiv:2311.17371 là bài survey năm 2023 về các chiến lược MAD. Phát hiện chính, được nhiều nghiên cứu khác lặp lại: các biến thể MAD *có cấu trúc tương tự* self-consistency (sample độc lập rồi tổng hợp) thường kém hơn self-consistency khi dùng cùng một budget. MAD giúp ích nhiều nhất khi các agent thực sự heterogeneous và cuộc debate có cấu trúc adversarial (một agent chuyên phản biện).

### Các mẫu hình nổi lên (emergent patterns) trong AgentVerse

AgentVerse (ICLR 2024, https://proceedings.iclr.cc/paper_files/paper/2024/file/578e65cdee35d00c708d4c64bce32971-Paper-Conference.pdf) ghi nhận hai hành vi nổi lên từ multi-agent debate ngay cả khi không được thiết kế tường minh:

- **Volunteer.** Một agent chủ động đề nghị giúp đỡ ("Tôi có thể làm bước tiếp theo") mà không cần được yêu cầu. Điều này hữu ích: nó phân bổ công việc cho agent có năng lực nhất cho một subtask.
- **Conformity.** Một agent thay đổi lập trường để khớp với một critic (agent phản biện), ngay cả khi critic đó sai. Đây chính là phiên bản debate của sycophancy (Lesson 14).

Conformity là lý do vì sao debate-until-agreement (debate đến khi đồng thuận) lại thưởng cho những "kẻ bắt nạt". Giới hạn số vòng cộng với một judge riêng biệt sẽ giúp giảm thiểu vấn đề này.

### Heterogeneity: nút vặn thực sự ảnh hưởng đến độ chính xác

Một xu hướng trong tài liệu thực nghiệm giai đoạn 2024-2026: thay một trong N agent của bạn bằng một base model khác cho mức tăng độ chính xác lớn hơn so với tăng N thêm 1. Trực giác ở đây là monoculture, mỗi nguồn lỗi độc lập mới có giá trị hơn một sample tương quan bổ sung.

Ở giới hạn, heterogeneity thắng numerosity (số lượng). Ba model khác nhau thắng năm bản sao của cùng một model trên hầu hết các task có ground truth rõ ràng.

### Các phương pháp jury

Framework Sibyl (được trích dẫn trong tài liệu Minsky-LLM) hình thức hóa khái niệm "jury" (bồi thẩm đoàn), một tập nhỏ các agent chuyên biệt tinh chỉnh câu trả lời bằng cách vote ở từng giai đoạn. Khác với majority vote đơn thuần, một jury có các vai trò: một agent thẩm vấn chéo, một agent cung cấp context, một agent chấm điểm tính hợp lý. Các phương pháp jury nằm ở điểm giữa giữa plain vote (rẻ, dễ dính monoculture) và full MAD (đắt, dễ dính conformity).

### Khi nào vote-with-debate chiếm ưu thế

- Câu hỏi có ground truth (fact, toán học, hành vi code). Sự hội tụ của vote có ý nghĩa.
- Các agent có thể truy cập các nguồn hoặc tool khác nhau (heterogeneity khả dụng).
- Số vòng bị giới hạn (thường 2-3 vòng) và có một judge hoặc verifier riêng biệt.
- Budget cho phép 3-5 agent. Vượt quá 5-7 agent trên topology graph, coordination tax sẽ chiếm ưu thế.

### Khi nào vote-with-debate gây hại

- Câu hỏi mang tính chất ý kiến (opinion-shaped). Các agent hội tụ về câu trả lời nào trông tự tin nhất, chứ không phải câu đúng nhất.
- Tất cả agent dùng chung một base model. Monoculture khiến consensus trở nên vô nghĩa.
- Số vòng không bị giới hạn. Conformity luôn thắng.
- Task đơn giản. Một agent duy nhất dùng self-consistency ở N=5 vừa rẻ hơn vừa chính xác tương đương.

## Thực hành xây dựng

`code/main.py` triển khai:

- `run_star(agents, hub, question)`, hub hỏi từng worker rồi tổng hợp kết quả.
- `run_chain(agents, question)`, tinh chỉnh tuần tự.
- `run_tree(root, children, question)`, phân cấp với tổng hợp ở độ sâu 2.
- `run_graph(agents, question, rounds)`, debate all-to-all, giới hạn số vòng.
- Một "núm vặn" heterogeneity được scripted: mỗi agent có một `error_bias` biểu thị mức độ sai lệch hệ thống của nó.
- Một harness đo lường chạy từng topology ở N=3, 5, 7 và báo cáo (accuracy, total_tokens, wallclock_simulated).

Chạy:

```
python3 code/main.py
```

Output kỳ vọng: một bảng topology × N → (accuracy, tokens, latency). Graph thắng ở N=3-5 trên các task kiểu research; star thắng trên các task fast-factual; graph ở N=7 cho thấy rõ coordination tax (latency tăng nhanh hơn accuracy).

## Áp dụng

`outputs/skill-topology-picker.md` là một skill đọc mô tả task và đề xuất một topology (star / chain / tree / graph), một giá trị N (số lượng agent), một hồ sơ heterogeneity (các base model nên dùng), và một giới hạn số vòng.

## Đưa vào thực tế

Với bất kỳ ensemble nào:

- Bắt đầu với **self-consistency ở N=5** dùng một base model mạnh. Đây là baseline rẻ.
- Nâng cấp lên **heterogeneous voting ở N=3** nếu độ chính xác quan trọng. Đo lường mức chênh lệch (delta).
- Chỉ nâng cấp lên **debate topology** nếu task có cấu trúc (research, nhiều bước) và việc giới hạn số vòng là khả thi.
- Luôn log lại cụm thiểu số (minority cluster). Khi một thiểu số liên tục đúng, đó là một tín hiệu về diversity.
- Benchmark wall-clock và số token song song với accuracy. "Accuracy tốt hơn nhưng chi phí gấp 10 lần" là một quyết định kinh doanh.

## Bài tập

1. Chạy `code/main.py`. Vẽ đường cong coordination-tax cho topology graph: accuracy theo N, tokens theo N. Đường cong đổi hướng (inflect) tại giá trị N nào?
2. Triển khai A-HMAD: ba agent với các bias cố tình khác nhau. Baseline all-same-bias so sánh thế nào với A-HMAD trên kịch bản tấn công monoculture từ Lesson 14?
3. Thêm một vai trò "judge" vào topology graph, không vote mà chỉ chấm điểm consensus cuối cùng. Điều này có thay đổi hành vi conformity nổi lên hay không?
4. Đọc paper AgentVerse (ICLR 2024). Xác định hành vi nổi lên nào biểu hiện rõ nhất trong triển khai của bạn. Bạn có thể gợi ra hành vi ngược lại bằng cách thay đổi prompt không?
5. Đọc MultiAgentBench (arXiv:2503.01935) mục 4 (các thí nghiệm về topology). Tái tạo kết quả "graph-wins-research" trên một task từ paper bằng harness của bạn.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Self-consistency | "Sample N lần, vote" | Wang 2022. Một model duy nhất, N sample ở temperature>0, majority vote trên các reasoning path. |
| Heterogeneity | "Các model khác nhau" | Ensemble gồm các base model hoặc họ prompt khác nhau. Phá vỡ monoculture. |
| MAD | "Multi-agent debate" | Thuật ngữ chung cho các agent trao đổi phản biện qua nhiều vòng. Xem Du 2023. |
| A-HMAD | "Adversarial Heterogeneous MAD" | Biến thể MAD nhấn mạnh các model khác nhau cộng cấu trúc adversarial. |
| Topology | "Ai nói chuyện với ai" | Star, chain, tree, graph. Quyết định cách thông tin lưu chuyển. |
| Coordination tax | "Lợi ích giảm dần" | Trên khoảng 4 agent ở graph, chi phí tăng nhanh hơn chất lượng. |
| Volunteer behavior | "Giúp đỡ không cần yêu cầu" | Mẫu hình nổi lên của AgentVerse: một agent chủ động đề nghị làm một bước. |
| Conformity behavior | "Đồng ý dưới áp lực" | Mẫu hình nổi lên của AgentVerse: một agent chỉnh lập trường theo một critic. |
| Jury | "Hội đồng chuyên biệt nhỏ" | Ensemble kiểu Sibyl có các vai trò (examiner, context, scorer). |

## Đọc thêm

- [Wang et al. — Self-Consistency Improves Chain of Thought Reasoning](https://arxiv.org/abs/2203.11171), baseline single-model
- [Du et al. — Improving Factuality and Reasoning via Multiagent Debate](https://arxiv.org/abs/2305.14325), cả số agent LẪN số vòng đều ảnh hưởng độc lập
- [MultiAgentBench / MARBLE](https://arxiv.org/abs/2503.01935), benchmark topology cho thấy graph tốt nhất cho research, chain tốt nhất cho pipeline
- [Should we be going MAD?](https://arxiv.org/abs/2311.17371), survey về chiến lược MAD, phát hiện MAD thường thua self-consistency khi cùng budget
- [AgentVerse (ICLR 2024)](https://proceedings.iclr.cc/paper_files/paper/2024/file/578e65cdee35d00c708d4c64bce32971-Paper-Conference.pdf), các mẫu hình nổi lên volunteer và conformity
- [MARBLE repo](https://github.com/ulab-uiuc/MARBLE), triển khai benchmark tham chiếu
