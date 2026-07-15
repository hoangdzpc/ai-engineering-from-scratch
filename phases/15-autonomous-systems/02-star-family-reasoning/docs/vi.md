# STaR, V-STaR, Quiet-STaR, Self-Taught Reasoning

> Vòng lặp self-improvement nhỏ nhất có thể nằm ngay trong rationale (chuỗi lý luận). Model sinh ra một chain of thought, giữ lại những chain nào cho ra đáp án đúng, rồi fine-tune trên chính những chain đó. Đó là STaR. V-STaR bổ sung thêm một verifier để việc chọn lựa ở inference-time tốt hơn. Quiet-STaR đẩy rationale xuống tận từng token. Cả ba đều hiệu quả. Không có cái nào là phép màu, vòng lặp này giữ lại bất kỳ shortcut nào tình cờ dẫn đến đáp án đúng.

**Loại:** Learn
**Ngôn ngữ:** Python (thư viện chuẩn, bootstrap-loop simulator)
**Yêu cầu trước:** Phase 13 · 01-03 (Reasoning và CoT), Phase 15 · 01 (long-horizon framing)
**Thời gian:** ~60 phút

## Vấn đề

Cách trực tiếp nhất để dạy một model biết reasoning là thu thập các reasoning trace do con người viết tay. Cách này tốn kém, chậm, và bị giới hạn bởi lượng chain-of-thought chất lượng cao mà con người sẵn lòng viết ra.

STaR (Self-Taught Reasoner, Zelikman et al., 2022) đặt câu hỏi: nếu để model tự viết rationale rồi tự chấm điểm dựa trên đáp án đã biết thì sao? Vòng lặp diễn ra như sau:

1. Sample một reasoning trace kèm đáp án.
2. Nếu đáp án cuối đúng, giữ lại trace đó.
3. Fine-tune model trên tập trace đã giữ.
4. Lặp lại.

Cách này có hiệu quả. Cả GSM8K và CommonsenseQA đều cải thiện mà không cần thêm annotation từ con người. Nhưng vòng lặp này có một bias cố hữu: bất kỳ rationale nào cho ra đáp án đúng đều được giữ lại, bất kể bản thân lý luận đó có sound (chặt chẽ) hay không. V-STaR (Hosseini et al., 2024) vá lỗ hổng này bằng một verifier được học; Quiet-STaR (Zelikman et al., 2024) tổng quát hóa ý tưởng này thành các rationale nội tại ở từng token.

## Khái niệm

### STaR: bootstrap trên những gì đã hiệu quả

Bắt đầu từ một base model có khả năng reasoning còn yếu. Với mỗi bài toán training, sample một rationale kèm đáp án. Nếu đáp án khớp với label, giữ lại bộ ba (bài toán, rationale, đáp án). Fine-tune model trên tập đã giữ. Lặp lại.

Có một điểm xoắn quan trọng. Nếu model không bao giờ giải đúng một bài toán, vòng lặp sẽ không thể học được gì từ bài đó. STaR bổ sung **rationalization**: với những bài toán model làm sai, tiêm (inject) đáp án đúng vào làm hint rồi re-prompt model để nó tạo ra một rationale dẫn đến đáp án đó. Các rationale được rationalize này được thêm vào tập training.

Kết quả trong paper gốc (Zelikman et al., 2022): một base model GPT-J cải thiện trên GSM8K từ 5.8% lên 10.7% qua nhiều vòng STaR lặp lại kèm rationalization, tức khoảng 5 điểm phần trăm tuyệt đối. Trên CommonsenseQA, GPT-J 6B được train bằng STaR đạt 72.5%, tương đương với một GPT-3 175B đã fine-tune (~73%), tức một model lớn hơn khoảng 30 lần được train trên rationale gán nhãn thủ công.

### V-STaR: train một verifier bằng DPO

STaR bỏ đi các rationale sai. Hosseini et al. (2024) nhận ra rằng những rationale đó cũng là dữ liệu: mỗi cặp (rationale, "cái này đúng hay sai") đều có thể dùng để train một verifier. Họ dùng Direct Preference Optimization trên cả solution đúng lẫn sai để xây dựng một ranker. Ở inference-time, sample N rationale rồi chọn lựa chọn hàng đầu của verifier.

Mức cải thiện được báo cáo: +4 đến +17 điểm phần trăm so với các baseline self-improvement trước đó trên GSM8K và MATH, với phần lớn mức tăng đến từ việc dùng verifier để chọn lựa ở inference-time thay vì để fine-tune thêm cho generator.

### Quiet-STaR: rationale nội tại ở từng token

Zelikman et al. (2024) đặt câu hỏi: nếu model học cách sinh ra một rationale nội tại ngắn tại mọi vị trí token, chứ không chỉ giữa bài toán và đáp án, thì sao? Quiet-STaR train một model để phát ra một "suy nghĩ" (thought) ẩn trước mỗi token được dự đoán, sau đó trộn dự đoán có nhận biết suy nghĩ (thought-aware) với dự đoán baseline thông qua một trọng số được học.

Kết quả: Mistral 7B đạt mức cải thiện zero-shot tuyệt đối trên GSM8K từ 5.9% lên 10.9% và trên CommonsenseQA từ 36.3% lên 47.2% mà không cần fine-tune riêng cho từng task. Model học được "khi nào cần suy nghĩ", các token khó nhận rationale nội tại dài hơn; các token dễ gần như không nhận gì.

### Vì sao cả ba phương pháp đều chia sẻ chung một mối lo về an toàn

Cả ba phương pháp đều dùng đáp án cuối làm tín hiệu gradient. Một rationale đạt được đáp án đúng thông qua lý luận sai lệch, khai thác shortcut, đoán mò, hoặc dùng một pattern không tổng quát hóa được, vẫn được reinforce (củng cố) tích cực. Trên các bài toán in-distribution, shortcut đó vẫn hoạt động. Trên các bài toán out-of-distribution, nó âm thầm thất bại.

Verifier của V-STaR giảm nhẹ vấn đề này bằng cách học cách xếp hạng các rationale, nhưng verifier lại được train trên cùng tập label đó. Nó có thể học cách ưu tiên một lý luận sai được trình bày đẹp mắt hơn là một sự không chắc chắn trung thực. Thiết kế an toàn hơn là kết hợp dữ liệu kiểu STaR với (a) process-supervised reward model (thưởng cho các bước trung gian, không chỉ đáp án cuối) và (b) đánh giá OOD (out-of-distribution) trên tập held-out để phá vỡ các shortcut đơn giản.

### So sánh

| Phương pháp | Tín hiệu training | Chi phí inference | Lãng phí dữ liệu | Failure mode đã biết |
|---|---|---|---|---|
| STaR | giữ (rationale, đáp án) nếu đúng | 1x | bỏ toàn bộ rationale sai | rationale dùng shortcut |
| STaR + rationalization | như trên + retry có hint đáp án đúng | 1x | ít hơn | rationale được rationalize có thể không plausible (thiếu tính thuyết phục) |
| V-STaR | STaR + verifier DPO từ cả hai lớp đúng/sai | Nx (best-of-N) | tối thiểu | verifier có thể reinforce sự sai lầm tự tin |
| Quiet-STaR | rationale từng token + trọng số trộn | 1.5-3x | tối thiểu | vẫn là gradient điều kiện theo đáp án |

### Vị trí của chủ đề này trong stack năm 2026

STaR đã cũ. Nhưng pattern này xuất hiện lại khắp nơi trong giai đoạn 2025-2026. RL trên các bài toán toán học có thể verify (DeepSeek-R1, Kimi-k1.5, o1) chính là tín hiệu gradient điều kiện theo đáp án của STaR, chỉ là được scale lên. Process reward model (Lightman et al., 2023; bài "Let's verify step by step" của OpenAI) là phương án thay thế theo hướng process-supervised. AlphaEvolve (Lesson 3) là STaR cho code, dùng một program evaluator thay cho label. Darwin Godel Machine (Lesson 4) là STaR cho chính agent scaffolding.

Hiểu STaR sẽ giúp mọi thứ ở trên trở nên sáng tỏ. Đây là vòng lặp self-improvement khả thi tối thiểu (minimum-viable).

```figure
reflection-loop
```

## Thực hành

`code/main.py` chạy một vòng lặp STaR mô phỏng trên một bài toán số học đơn giản. Bạn có thể quan sát:

- Độ chính xác tăng lên qua các vòng bootstrap như thế nào.
- Shortcut lẻn vào ra sao: simulator có một lớp rationale "lazy" (lười biếng) cho ra đáp án đúng 40% số lần nhưng tổng quát hóa kém. Quan sát xem STaR có giữ lại chúng không.
- Một verifier (kiểu V-STaR) giúp ích ở inference như thế nào nhưng không thể loại bỏ hoàn toàn các shortcut đã được đưa vào trong quá trình training.

## Sản phẩm đầu ra

`outputs/skill-star-loop-reviewer.md` giúp bạn audit một pipeline self-taught-reasoning được đề xuất trước khi bạn train trên nó.

## Bài tập

1. Chạy simulator. Đặt tần suất shortcut về 0, rồi về 0.4. Độ chính xác cuối cùng khác biệt bao nhiêu giữa hai lần chạy, dù cả hai đều đạt >90% trên training distribution?

2. Thêm một bài test OOD held-out vào simulator. Lấy các bài toán từ một distribution khác rồi đánh giá model đã bootstrap trên cả tập in-distribution lẫn tập OOD. Định lượng khoảng cách (gap) giữa hai kết quả.

3. Đọc paper Quiet-STaR (arXiv:2403.09629), Section 3. Giải thích token "end-of-thought" và mixing-weight head, mỗi cái trong ba câu.

4. So sánh bộ lọc keep-if-correct của STaR với một phương án thay thế process-supervised thưởng riêng cho từng bước rationale. Xác định khác biệt về chi phí gán nhãn và khác biệt khả dĩ về chất lượng.

5. Thiết kế một cách đánh giá có thể bắt được các rationale dùng shortcut trong một model đã deploy. Không cần hoàn hảo, chỉ cần phá vỡ được những shortcut đơn giản nhất mà một vòng lặp STaR sẽ reinforce.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|---|---|---|
| STaR | "Self-Taught Reasoner" | Fine-tune trên các rationale do model tự sinh ra và cho đáp án đúng; lặp lại |
| Rationalization | "Retry có hint" | Tiêm đáp án đúng và re-prompt để lấy rationale, cho những bài toán mà base model làm sai |
| V-STaR | "Verifier STaR" | Train một verifier bằng DPO trên cả rationale đúng lẫn sai, dùng nó để chọn lựa ở inference-time |
| Quiet-STaR | "Rationale từng token" | Sinh ra các suy nghĩ ẩn tại mọi vị trí token; trộn với dự đoán baseline |
| Answer-conditioned gradient | "Tín hiệu dựa trên outcome" | Vòng lặp training thưởng cho đáp án cuối, không phải các bước reasoning |
| Process reward model | "Verifier theo từng bước" | Reward model được train trên độ đúng đắn của từng bước, không phải outcome, đối lập với STaR |
| Shortcut rationale | "Đáp án đúng, lý luận sai" | Một rationale đạt đến label thông qua một pattern không tổng quát hóa được; STaR vẫn giữ lại những rationale này |

## Đọc thêm

- [Zelikman et al. (2022). STaR: Bootstrapping Reasoning With Reasoning](https://arxiv.org/abs/2203.14465), paper gốc.
- [Hosseini et al. (2024). V-STaR: Training Verifiers for Self-Taught Reasoners](https://arxiv.org/abs/2402.06457), bổ sung verifier DPO cho việc chọn lựa ở inference-time.
- [Zelikman et al. (2024). Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking](https://arxiv.org/abs/2403.09629), rationale nội tại theo từng token.
- [Lightman et al. (2023). Let's Verify Step by Step](https://arxiv.org/abs/2305.20050), process reward model, tín hiệu gradient thay thế.
- [DeepSeek-R1 paper (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948), RL trên các task có thể verify, STaR được scale lên tầm frontier training.
