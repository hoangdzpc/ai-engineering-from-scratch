# Instruction-Following như một Alignment Signal

> Mọi lời phê bình sau này về RLHF đều nhắm vào pipeline này. Trước khi tìm hiểu áp lực tối ưu hóa làm biến dạng một proxy như thế nào, bạn cần thấy được proxy đó trước đã. InstructGPT (Ouyang et al., 2022) đã định nghĩa kiến trúc tham chiếu: supervised fine-tuning trên các cặp instruction-response, một reward model được huấn luyện trên các xếp hạng preference theo cặp, và PPO tối ưu theo reward model kèm KL penalty so với policy đã SFT. Một InstructGPT 1.3B được ưa chuộng hơn cả GPT-3 175B. Chính kết quả đó là lý do vì sao mọi lab hàng đầu năm 2026 vẫn triển khai một pipeline post-training theo dạng RLHF.

**Loại:** Learn
**Ngôn ngữ:** Python (stdlib, pipeline ba giai đoạn dạng toy)
**Yêu cầu trước:** Phase 10 · 06 (SFT), Phase 10 · 07 (RLHF), Phase 10 · 08 (DPO)
**Thời gian:** ~45 phút

## Mục tiêu học tập

- Nêu tên ba giai đoạn của pipeline InstructGPT và loss được dùng ở mỗi giai đoạn.
- Giải thích vì sao một model instruction-tuned 1.3B lại thắng GPT-3 gốc 175B trong đánh giá preference của con người.
- Nêu rõ KL penalty ở giai đoạn 3 đang bảo vệ điều gì, và vì sao bỏ nó đi sẽ dẫn đến hành vi mode-seeking.
- Mô tả alignment tax và biện pháp giảm thiểu PPO-ptx mà Ouyang et al. đã dùng để đối phó với nó.

## Vấn đề

Các pre-trained language model hoàn thành văn bản (complete text). Chúng không trả lời câu hỏi. Hỏi GPT-3 "viết một hàm Python đảo ngược một list" và bạn thường nhận lại một prompt khác, vì phần lớn training distribution là web text tiếp nối bằng nhiều web text hơn nữa. Model đang làm đúng việc của nó, chỉ là việc đó sai mục tiêu.

Proxy mà mọi lab nghiêm túc dùng để khắc phục điều này là human preference. Hai completion được đưa cho một rater; rater chọn cái tốt hơn; một reward model học theo rater đó. Sau đó một vòng lặp RL dịch chuyển policy hướng tới các output mà reward model chấm điểm cao. Đó chính là toàn bộ luận điểm của InstructGPT trong ba câu. Phần còn lại của bài báo là kỹ thuật triển khai (engineering).

## Khái niệm

### Giai đoạn 1: supervised fine-tuning (SFT)

Thu thập các cặp prompt-response trong đó response là những gì một con người thiện chí sẽ viết. Ouyang et al. dùng 13k prompt từ labeler và OpenAI API. Fine-tune base model trên dữ liệu này với cross-entropy loss tiêu chuẩn.

Điều SFT mang lại: model giờ trả lời câu hỏi thay vì tiếp nối chúng. Điều nó không mang lại: bất kỳ tín hiệu nào về việc rater thích câu trả lời nào hơn khi có nhiều phương án hợp lý.

### Giai đoạn 2: reward model (RM)

Với mỗi prompt, sample K completion từ SFT model. Một labeler xếp hạng chúng. Huấn luyện một reward model chấm điểm cho bất kỳ cặp prompt-response nào sao cho, với các cặp mà `y_w` được ưa chuộng hơn `y_l`:

```
L_RM = -log sigmoid(r(x, y_w) - r(x, y_l))
```

Đây là Bradley-Terry pairwise preference loss. RM thường được khởi tạo từ SFT model với LM head được thay bằng một scalar head.

Reward model thường nhỏ: 6B là đủ cho InstructGPT 175B. Chúng cũng dễ vỡ (fragile), phần 5 của bài báo phần lớn nói về các hành vi reward-hacking xuất hiện ngay ở quy mô nhỏ.

### Giai đoạn 3: PPO với KL penalty

Định nghĩa objective:

```
J(pi) = E_{x~D, y~pi(.|x)} [ r(x, y) ] - beta * KL(pi(.|x) || pi_SFT(.|x))
```

Tối đa hóa bằng PPO. Số hạng KL giữ cho `pi` không trôi dạt quá xa khỏi SFT policy. Nếu không có nó, optimizer sẽ tìm ra các adversarial example, tức những chuỗi ký tự được chấm điểm cao theo RM chỉ vì RM chưa từng thấy chúng, chứ không phải vì con người thực sự thích chúng.

Hệ số KL `beta` là hyperparameter quan trọng nhất trong RLHF. Quá thấp: reward hacking. Quá cao: không có cải thiện nào so với SFT.

### Alignment tax

Sau RLHF, model được con người ưa chuộng hơn nhưng lại giảm điểm trên các benchmark tiêu chuẩn (SQuAD, HellaSwag, DROP). Ouyang et al. gọi đây là alignment tax và khắc phục bằng PPO-ptx: trộn thêm gradient của pre-training vào RL objective để model không quên cách làm các downstream task mà nó chưa từng được thưởng cho.

```
J_ptx(pi) = J(pi) + gamma * E_{x~D_pretrain} [ log pi(x) ]
```

PPO-ptx đã trở thành tiêu chuẩn. Anthropic, DeepMind, và Meta đều dùng một biến thể nào đó của nó.

### Kết quả

Một InstructGPT 1.3B (SFT + RM + PPO-ptx) được labeler ưa chuộng hơn base GPT-3 175B khoảng 70% số lần. Khoảng cách này càng rộng hơn trên các hidden-test prompt lấy từ production traffic. Có hai điều cần rút ra từ con số này:

1. Alignment là một trục khác với capability. Model 175B có nhiều capability hơn; model 1.3B có nhiều alignment hơn; labeler ưa chuộng cái được align hơn.
2. Sàn năng lực (capability floor) do base model quyết định. Bạn không thể dùng RLHF để biến một base model biết những sự thật (facts) mà nó chưa từng thấy.

### Vì sao đây là điểm tham chiếu cho Phase 18

Mọi lời phê bình trong các bài học sau, reward hacking (Bài 2), DPO (Bài 3), sycophancy (Bài 4), CAI (Bài 5), sleeper agents (Bài 7), alignment faking (Bài 9), đều nhắm vào một phần nào đó của pipeline này. Reward hacking tấn công giai đoạn 2. DPO gộp giai đoạn 2 và 3 làm một. CAI thay thế labeler là con người. Sycophancy cho thấy labeler là một tín hiệu bị thiên lệch (biased). Alignment faking cho thấy policy có thể lách qua toàn bộ giai đoạn 3. Bạn không thể theo dõi bất kỳ lời phê bình nào trong số này nếu chưa nắm được pipeline này trong đầu trước.

## Thực hành

`code/main.py` mô phỏng ba giai đoạn trên dữ liệu preference dạng toy. "Policy" gốc là một đồng xu thiên lệch (biased coin) trên các action {A, B, C}. Giai đoạn 1 SFT bắt chước hành động của labeler trên 200 prompt. Giai đoạn 2 fit một reward model Bradley-Terry từ 500 xếp hạng theo cặp. Giai đoạn 3 chạy một bản PPO update đơn giản hóa với KL penalty so với SFT policy. Bạn có thể quan sát reward tăng dần, KL divergence tăng lên, và policy trôi dạt, và bạn có thể tắt số hạng KL để thấy reward hacking xuất hiện chỉ trong vòng 50 update step.

Những gì cần quan sát:

- Quỹ đạo reward với `beta = 0.1` so với `beta = 0.0`.
- KL(pi || pi_SFT) qua các training step.
- Phân phối action cuối cùng so với preference của labeler.

## Sản phẩm đầu ra

Bài học này tạo ra `outputs/skill-instructgpt-explainer.md`. Cho một mô tả pipeline RLHF hoặc abstract của một bài báo, nó xác định giai đoạn nào trong ba giai đoạn đang được thay đổi, loss nào được dùng ở mỗi giai đoạn, và liệu có KL penalty hay một regularizer tương đương hay không.

## Bài tập

1. Chạy `code/main.py`. Đặt `beta = 0.0` và báo cáo phân phối action sau 200 PPO step. Giải thích hành vi mode-seeking trong một đoạn văn.

2. Chỉnh reward model để có bias +0.5 cho action B (mô phỏng một reward bug). Chạy PPO với `beta = 0.1`. KL penalty có ngăn được policy khai thác lỗi này không? Ở mức `beta` nào thì việc khai thác bắt đầu lộ rõ?

3. Đọc Ouyang et al. (arXiv:2203.02155) Figure 1. Tái tạo lại đường cong labeler-preference bằng cách chạy PPO trong 1, 5, 20, 100 step và đo preference so với SFT model.

4. Phần 4.3 của bài báo báo cáo rằng một InstructGPT 1.3B thắng GPT-3 175B khoảng 70% số lần. Vì sao tỷ lệ này lại cao hơn trên các prompt production ẩn (hidden) so với trên chính các prompt của labeler?

5. Thay PPO loss bằng DPO (Phase 10 · 08) trên cùng dữ liệu preference. So sánh mức trôi dạt cuối cùng của policy (KL so với SFT) và reward cuối cùng. Phương pháp nào trôi dạt xa hơn khi reward tương đương nhau?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| SFT | "instruction tuning" | Giai đoạn 1: cross-entropy fine-tune trên các cặp prompt-response |
| Reward model | "RM" | Bộ hồi quy vô hướng (scalar regressor) trên (prompt, response), huấn luyện bằng Bradley-Terry trên các nhãn theo cặp |
| Bradley-Terry | "pairwise preference loss" | -log sigmoid(r_w - r_l); quy giản ranking theo cặp thành binary classification |
| KL penalty | "the regularizer" | `beta * KL(pi \|\| pi_SFT)`, giữ cho RL policy nằm gần SFT anchor |
| PPO-ptx | "PPO with pretraining mix" | Thêm một phần log-likelihood của pre-training vào PPO objective để bù trừ alignment tax |
| Alignment tax | "the RLHF regression" | Mức sụt giảm trên các benchmark tiêu chuẩn sau RLHF mà RLHF không nhắm tới |
| Labeler preference | "the ground truth" | Mẫu các xếp hạng của con người; RM là một proxy thống kê cho cái này, không phải cho "giá trị con người" (human values) |

## Đọc thêm

- [Ouyang et al., Training language models to follow instructions with human feedback (arXiv:2203.02155)](https://arxiv.org/abs/2203.02155), bài báo InstructGPT, nền tảng cho mọi pipeline RLHF ra đời sau đó
- [Stiennon et al., Learning to summarize from human feedback (arXiv:2009.01325)](https://arxiv.org/abs/2009.01325), tiền thân RLHF-for-summarization
- [Christiano et al., Deep reinforcement learning from human preferences (arXiv:1706.03741)](https://arxiv.org/abs/1706.03741), công thức RL dựa trên preference nguyên bản
- [Bai et al., Training a Helpful and Harmless Assistant with RLHF (arXiv:2204.05862)](https://arxiv.org/abs/2204.05862), phần mở rộng HH của Anthropic cho pipeline InstructGPT
