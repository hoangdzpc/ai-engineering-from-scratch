# Society of Mind và Multi-Agent Debate

> Tiền đề năm 1986 của Minsky, rằng trí tuệ là một "xã hội" của các chuyên gia (society of specialists), cứ mỗi thập kỷ lại được tái khám phá. Năm 2023, Du et al. đã biến nó thành một thuật toán cụ thể: nhiều instance LLM cùng đề xuất câu trả lời, đọc câu trả lời của nhau, phản biện, rồi cập nhật. Qua N vòng, chúng hội tụ về một consensus (đồng thuận) vượt trội hơn cả zero-shot CoT lẫn reflection trên sáu benchmark về reasoning và factuality. Có hai phát hiện quan trọng: cả **số lượng agent** và **số vòng lặp** đều đóng góp một cách độc lập vào kết quả. Một "xã hội" agent vượt trội hơn độc thoại của một agent đơn lẻ; và trao đổi qua nhiều vòng vượt trội hơn voting một lần (one-shot).

**Loại:** Học + Xây dựng
**Ngôn ngữ:** Python (stdlib)
**Kiến thức nền:** Phase 16 · 04 (Primitive Model)
**Thời gian:** ~60 phút

## Vấn đề

Self-consistency, tức là lấy mẫu một model nhiều lần rồi chọn câu trả lời đa số, là cải tiến reasoning rẻ nhất bạn có thể gắn thêm vào. Nó có hiệu quả, nhưng bão hòa rất nhanh. Bạn có thể tăng gấp đôi số lượng mẫu mà không thấy thêm bước nhảy đáng kể nào.

Debate (tranh luận) phá vỡ sự bão hòa đó. Thay vì N mẫu độc lập từ một model, N agent đọc reasoning của nhau và điều chỉnh lại. Sự tương quan giữa các mẫu giảm xuống (chúng không còn i.i.d. nữa), và điểm hội tụ thường đúng ở những chỗ mà voting i.i.d. lại sai một cách đầy tự tin.

## Khái niệm

### Thuật toán của Du et al. 2023

Từ arXiv:2305.14325 (ICML 2024):

1. Mỗi agent trong số N agent đưa ra một câu trả lời ban đầu cho câu hỏi.
2. Với mỗi vòng r = 2..R: mỗi agent được cho xem câu trả lời của các agent khác ở vòng r-1 và được yêu cầu "xem xét những câu trả lời này rồi đưa ra câu trả lời cập nhật của bạn."
3. Sau R vòng, lấy majority-vote (biểu quyết theo số đông) trên các câu trả lời cuối cùng.

Bài báo thử nghiệm trên MMLU, GSM8K, biographies, MATH, và các benchmark về factuality. Debate luôn vượt trội hơn CoT và Self-Reflection.

### Hai "núm điều chỉnh" độc lập

Các ablation (thí nghiệm loại bỏ từng phần) từ cùng bài báo:

- **Chỉ riêng số lượng agent** (1 vòng, majority vote của N agent) vượt trội hơn single-agent trên hầu hết task, nhưng sẽ đạt ngưỡng bão hòa (plateau).
- **Chỉ riêng số vòng lặp** (1 agent tự xem lại reasoning trước đó của chính mình) gần như không giúp ích gì, đây là điểm yếu đã biết của reflection.
- **Cả hai kết hợp** mới tạo ra những bước nhảy lớn. Chính sự trao đổi qua nhiều vòng giữa nhiều agent mới thúc đẩy được mức cải thiện đáng kể.

### Tại sao nó hiệu quả

Có hai cơ chế:

1. **Tiếp xúc với sự bất đồng.** Khi một agent thấy chuỗi reasoning của agent khác dẫn đến kết luận khác, nó buộc phải hoặc bảo vệ lập luận của mình hoặc cập nhật lại. Dù theo hướng nào, context cho vòng r+1 cũng phong phú hơn vòng r.
2. **Giảm lỗi tương quan (correlated error).** Trong self-consistency, tất cả các mẫu đều đến từ cùng một model, nên lỗi của chúng tương quan với nhau, tức là bạn đang lấy trung bình để rồi ra một câu trả lời sai một cách đầy tự tin. Các model khác nhau hoặc seed khác nhau sẽ giúp giảm tương quan. Các *góc nhìn được tranh luận* khác nhau càng giảm tương quan hơn nữa.

### Debate không đồng nhất (Heterogeneous debate)

A-HMAD và các nghiên cứu tiếp nối liên quan sử dụng *các base model khác nhau* cho các agent khác nhau. Việc để Llama + Claude + GPT tranh luận với nhau giúp giảm hiện tượng monoculture collapse (sụp đổ do đồng nhất hóa, xem Lesson 26), vì lỗi tương quan của một họ model sẽ không xuất hiện ở các model khác.

Nhược điểm: một model yếu tham gia tranh luận có thể kéo cả consensus về phía câu trả lời sai của nó (xem "Should we be going MAD?", arXiv:2311.17371).

### NLSOM, phần mở rộng 129 agent

Zhuge et al. ("Mindstorms in Natural Language-Based Societies of Mind," arXiv:2305.17066) đã mở rộng ý tưởng này lên các "xã hội" gồm 129 thành viên. Kết quả: khả năng chuyên môn hóa (specialization) và tự tổ chức (self-organization) xuất hiện khi tăng quy mô, và hệ thống vượt trội hơn single-agent trên các task như visual question answering.

### Các chế độ thất bại (Failure modes)

- **Sycophancy cascade (hiệu ứng dây chuyền a dua).** Tất cả agent đều nhượng bộ theo agent nào nghe có vẻ tự tin nhất. Cuộc tranh luận sụp đổ về phía "tiếng nói to nhất". Việc prompt để tạo vai trò đối nghịch ("một agent bắt buộc phải bảo vệ lập trường ngược lại") sẽ giúp khắc phục.
- **Trôi chủ đề (Topic drift).** Qua nhiều vòng, cuộc tranh luận có thể trôi dạt khỏi câu hỏi ban đầu. Cách giảm thiểu: chèn lại câu hỏi gốc ở mỗi vòng.
- **Bùng nổ chi phí tính toán (Compute blowup).** N agent × R vòng = N·R lần gọi LLM, mỗi lần context lại phình to hơn. Một cuộc debate 5 agent, 5 vòng là 25 lần gọi với context ngày càng lớn. Chi phí trên mỗi câu hỏi có thể vượt quá 10 lần so với một lần gọi CoT đơn lẻ.

## Thực hành

`code/main.py` chạy một cuộc debate 3 agent × 3 vòng trên một câu hỏi toán học, trong đó mỗi agent bắt đầu với một câu trả lời khác nhau (có thể sai). Các agent được lập trình sẵn (scripted), mỗi lần "cập nhật" là lấy trung bình có trọng số câu trả lời của các agent lân cận theo một mức độ tự tin được lập trình sẵn. Sự hội tụ được thể hiện rõ trong log theo từng vòng.

Demo cho thấy hai hiệu ứng chính:

- Chỉ một vòng trao đổi đã giúp các agent tiến gần hơn đến câu trả lời đúng.
- Các vòng thêm sau vòng 2 cho thấy lợi ích giảm dần (đúng như hiện tượng bão hòa mà Du et al. quan sát được).

Chạy:

```
python3 code/main.py
```

## Ứng dụng

`outputs/skill-debate-configurator.md` cấu hình một cuộc debate cho một task mới: số lượng agent, số vòng lặp, mức độ không đồng nhất (cùng một model hay pha trộn nhiều model), phân bổ vai trò (đối xứng hay có một agent đối nghịch). Nó cũng ước tính chi phí token trước khi bạn chạy.

## Triển khai

Nếu bạn triển khai debate trong thực tế:

- **Giới hạn tối đa 3 vòng.** Du et al. cho thấy 3 vòng đã nắm bắt được phần lớn lợi ích. Thêm vòng chỉ tốn thêm chi phí, không tăng chất lượng.
- **Giới hạn tối đa 5 agent.** Vượt quá 5 agent, sự phình to của context và chi phí sẽ lấn át lợi ích.
- **Mặc định dùng heterogeneous (không đồng nhất).** Ít nhất hai base model khác nhau trong pool.
- **Vị trí đối nghịch (adversarial slot).** Một agent được prompt để luôn phản biện. Giúp phá vỡ hiệu ứng sycophancy.
- **Ghi log mọi vòng.** Các hệ thống debate che giấu các vòng trung gian sẽ không thể debug hay audit được.

## Bài tập

1. Chạy `code/main.py`, sau đó đặt số vòng thành 5 và quan sát lợi ích giảm dần. Ở vòng nào thì sự hội tụ thêm dừng lại?
2. Thêm một agent thứ tư với vai trò đối nghịch: luôn phản đối ý kiến đa số hiện tại. Điều này phá vỡ hay cải thiện sự hội tụ?
3. Vẽ (in ra) agreement score theo từng vòng (tỷ lệ agent đồng ý với câu trả lời đa số). Khi nào nó đạt 1.0, và điều đó có tương đương với "đúng" hay không?
4. Đọc Mục 4 (ablation) của Du et al. Tái hiện lại kết quả "chỉ agent" so với "chỉ vòng lặp" so với "cả hai" bằng đoạn code này.
5. Đọc "Should we be going MAD?" (arXiv:2311.17371) và liệt kê hai biến thể debate ngoài round-robin, ví dụ: judge-led (có giám khảo dẫn dắt), chain-of-debate, adversarial.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Society of Mind | "Ý tưởng của Minsky" | Trí tuệ như là các chuyên gia tương tác với nhau; khung khái niệm năm 1986 nay được hiện thực hóa qua LLM debate. |
| Multi-agent debate | "Các agent tranh luận" | N agent đề xuất, phản biện lẫn nhau, điều chỉnh qua R vòng, rồi majority-vote. |
| Consensus | "Chúng đồng ý" | Không phải chân lý nhận thức luận (epistemic truth), chỉ là tỷ lệ theo đa số. Có thể sai một cách đầy tự tin. |
| Rounds (vòng lặp) | "Các bước trao đổi" | Một vòng là mỗi agent đọc các agent khác rồi cập nhật một lần. |
| Heterogeneous debate | "Pha trộn các họ model" | Dùng các base model khác nhau để giảm tương quan lỗi. |
| Sycophancy cascade | "Mọi người đều đồng ý với người nói to nhất" | Chế độ thất bại của debate khi các agent nhượng bộ theo agent tự tin nhất bất kể đúng sai. |
| NLSOM | "Xã hội 129 agent" | Natural-language society of mind; phiên bản mở rộng quy mô của Zhuge et al. |
| Correlated error (lỗi tương quan) | "Cùng model, cùng lỗi" | Lý do self-consistency bị bão hòa; debate qua các góc nhìn khác nhau giúp giảm tương quan. |

## Đọc thêm

- [Du et al., Improving Factuality and Reasoning in Language Models through Multiagent Debate](https://arxiv.org/abs/2305.14325), bài báo tham chiếu chính, ICML 2024
- [Zhuge et al., Mindstorms in Natural Language-Based Societies of Mind](https://arxiv.org/abs/2305.17066), NLSOM với 129 agent
- [Should we be going MAD? A Look at Multi-Agent Debate Strategies for LLMs](https://arxiv.org/abs/2311.17371), benchmark các biến thể debate
- [Debate project page](https://composable-models.github.io/llm_debate/), code, demo, và chi tiết ablation của Du et al.
