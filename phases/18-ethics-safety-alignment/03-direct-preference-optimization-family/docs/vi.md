# Họ hàng Direct Preference Optimization

> Rafailov và cộng sự (2023) chỉ ra rằng nghiệm tối ưu của RLHF có dạng đóng (closed form) theo dữ liệu preference, nên ta có thể bỏ qua reward model tường minh và tối ưu policy trực tiếp. Insight này sinh ra cả một họ thuật toán, IPO, KTO, SimPO, ORPO, BPO, mỗi cái sửa một failure mode của DPO. Đến năm 2026, các direct alignment algorithm được dùng trong nhiều post-training run hàng đầu hơn cả PPO. Nhưng đường cong over-optimization ở Lesson 2 vẫn đúng: DAA không thoát khỏi Goodhart, chúng chỉ chuyển chỗ mà Goodhart "cắn".

**Loại:** Học
**Ngôn ngữ:** Python (thư viện chuẩn, bộ so sánh six-variant preference-loss)
**Kiến thức nền:** Phase 18 · 01 (InstructGPT), Phase 18 · 02 (Reward hacking), Phase 10 · 08 (DPO cơ bản)
**Thời lượng:** ~75 phút

## Mục tiêu học tập

- Suy ra dạng đóng của DPO từ nghiệm tối ưu của RLHF-with-KL.
- Nêu được failure mode mà mỗi thuật toán trong IPO, KTO, SimPO, ORPO, BPO sửa trong DPO.
- Phân biệt "implicit reward gap" với "preference strength" và giải thích vì sao identity mapping của IPO lại quan trọng.
- Giải thích vì sao Rafailov và cộng sự (NeurIPS 2024) chứng minh DAA vẫn over-optimize dù không có RM tường minh.

## Vấn đề

Objective của RLHF (Lesson 1):

```
max_pi E_{x,y~pi} [ r(x, y) ] - beta * KL(pi || pi_ref)
```

có nghiệm tối ưu đã biết:

```
pi*(y|x) = (1/Z(x)) * pi_ref(y|x) * exp(r(x, y) / beta)
```

Vậy reward được định nghĩa ngầm (implicitly) qua tỷ số giữa policy tối ưu và policy tham chiếu:

```
r(x, y) = beta * log(pi*(y|x) / pi_ref(y|x)) + beta * log Z(x)
```

Thay biểu thức này vào Bradley-Terry preference likelihood, hàm phân hoạch (partition function) `Z(x)` sẽ triệt tiêu vì nó chỉ phụ thuộc vào `x`. Cái còn lại là một loss chỉ phụ thuộc tham số của policy, không cần reward model. Đó chính là DPO.

Điểm cần lưu ý: phép suy diễn này giả định rằng nghiệm tối ưu là đạt được, dữ liệu preference nằm trong phân phối (in-distribution), và reference policy là mỏ neo mode thật sự. Không giả định nào trong số này đúng hoàn toàn. Mỗi thành viên trong họ thuật toán này sửa một giả định bị vi phạm khác nhau.

## Khái niệm

### DPO (Rafailov và cộng sự, 2023)

```
L_DPO = -log sigmoid(
  beta * log(pi(y_w | x) / pi_ref(y_w | x))
  - beta * log(pi(y_l | x) / pi_ref(y_l | x))
)
```

Những gì có thể sai:

- Implicit reward gap `beta * (log(pi/pi_ref)_w - log(pi/pi_ref)_l)` là không bị chặn. Một preference rất nhỏ có thể tạo ra một gap lớn tùy ý.
- Loss này đẩy log-prob của chosen và rejected theo hai hướng ngược nhau. Nó có thể kéo log-prob tuyệt đối của chosen xuống, miễn là rejected giảm nhanh hơn. Đây là hiện tượng Degraded Chosen Response.
- Các cặp preference out-of-distribution (cặp rare-rare so với rare-rare) tạo ra implicit reward tùy tiện.

### IPO (Azar và cộng sự, 2024)

Identity Preference Optimization thay log-sigmoid bằng một identity mapping trên xác suất preference. Loss trở thành squared-error trên một target bị chặn:

```
L_IPO = (log(pi(y_w | x) / pi_ref(y_w | x)) - log(pi(y_l | x) / pi_ref(y_l | x)) - 1/(2 beta))^2
```

Margin bị chặn bởi `1/(2 beta)`. Preference strength và implicit-reward gap tỷ lệ thuận với nhau. Không có hiện tượng "nổ" (blow-up).

### KTO (Ethayarajh và cộng sự, 2024)

Kahneman-Tversky Optimization bỏ hẳn cấu trúc theo cặp (pairwise). Chỉ cần một output được gán nhãn đơn lẻ và một tín hiệu nhị phân "desirable" hoặc "undesirable", nó ánh xạ sang một utility theo prospect theory:

```
v(x, y) = sigma(beta * log(pi(y|x) / pi_ref(y|x)) - z_ref)
```

với trọng số khác nhau cho gains và losses (loss aversion, tức "ngại mất mát"). Lợi ích: có thể dùng dữ liệu unpaired, vốn dồi dào hơn nhiều.

### SimPO (Meng và cộng sự, 2024)

Simple Preference Optimization căn chỉnh tín hiệu huấn luyện khớp với generation. Bỏ hẳn reference policy và chuẩn hóa log-likelihood theo độ dài:

```
L_SimPO = -log sigmoid(
  (beta / |y_w|) * log pi(y_w | x)
  - (beta / |y_l|) * log pi(y_l | x)
  - gamma
)
```

kèm một margin `gamma` để ổn định. Việc chuẩn hóa theo độ dài loại bỏ động cơ khai thác failure mode length-bias của DPO (câu `y_w` dài hơn tự nhiên cho gap log-prob lớn hơn do cách xây dựng công thức).

### ORPO (Hong và cộng sự, 2024)

Odds-Ratio Preference Optimization thêm một số hạng preference vào negative log-likelihood chuẩn của SFT:

```
L_ORPO = L_NLL(y_w) + lambda * L_OR
L_OR = -log sigmoid(log(odds(y_w) / odds(y_l)))
```

Không cần reference policy, số hạng SFT đóng vai trò regularizer. Huấn luyện trong một giai đoạn duy nhất, từ base model thẳng tới aligned model. Không cần checkpoint SFT riêng.

### BPO (bài nộp ICLR 2026, OpenReview id=b97EwMUWu7)

Xác định vấn đề Degraded Chosen Responses: DPO giữ được thứ tự xếp hạng `y_w > y_l`, nhưng log-prob tuyệt đối của `y_w` có thể tụt xuống. BPO thêm một dòng correction duy nhất để phạt các bước dịch chuyển đi xuống trên chosen response. Kết quả báo cáo là tăng +10.1% accuracy trên Llama-3.1-8B-Instruct ở bài toán math reasoning so với DPO.

### Kết quả phổ quát: DAA vẫn over-optimize

Rafailov và cộng sự trong "Scaling Laws for Reward Model Overoptimization in Direct Alignment Algorithms" (NeurIPS 2024) đã huấn luyện policy bằng DPO, IPO, SLiC trên nhiều dataset với các KL budget khác nhau. Các đường cong gold-reward theo KL đều có cùng hình dạng peak-and-collapse như Gao và cộng sự từng chỉ ra. Implicit reward truy vấn các mẫu out-of-distribution trong quá trình huấn luyện; KL regularization không làm ổn định được điều này.

DAA không thoát khỏi Goodhart. Chúng chỉ chuyển bề mặt mà Goodhart "cắn" từ "reward model bị over-optimize" sang "tỷ số reference policy bị over-optimize". Cách sửa phổ quát, dữ liệu tốt hơn, ensemble, dừng sớm (early stopping), đều áp dụng được cho cả hai trường hợp.

### Chọn giữa các thuật toán này (2026)

- Nếu có nhiều dữ liệu preference dạng cặp (paired): dùng DPO với beta thận trọng, dùng SimPO nếu thấy rõ length bias.
- Nếu có phản hồi nhị phân dạng unpaired: dùng KTO.
- Nếu muốn pipeline một giai đoạn từ base model: dùng ORPO.
- Nếu thấy chosen log-prob bị suy giảm trong log của DPO: dùng BPO.
- Nếu preference strength biến động mạnh và DPO bị bão hòa (saturating): dùng IPO.

Mọi phòng lab đều chạy cả năm phương pháp trên cùng một battery và chọn ra phương pháp thắng cho từng task cụ thể. Không có lý do gì để nghiệm tối ưu giống nhau giữa math reasoning và safety.

```figure
dpo-margin
```

## Thực hành

`code/main.py` so sánh sáu loss (DPO, IPO, KTO, SimPO, ORPO, BPO) trên một bộ dữ liệu preference đồ chơi (toy), trong đó preference strength thật sự thay đổi theo từng cặp. Mỗi loss được tối ưu trên cùng một mẫu 500 cặp với một policy softmax nhỏ. Vẽ đồ thị win rate cuối cùng, độ trôi (drift) của chosen-log-prob, và độ trải rộng của implicit-reward theo từng phương pháp.

## Đưa vào sản phẩm

Bài học này tạo ra `outputs/skill-preference-loss-selector.md`. Cho trước thống kê dataset (paired hay unpaired, preference strength biến động hay đồng đều, phân phối độ dài) và một mục tiêu (một giai đoạn duy nhất hay SFT-rồi-đến-preference), hãy đề xuất một preference loss và báo cáo failure mode mà nó bảo vệ khỏi.

## Bài tập

1. Chạy `code/main.py`. Báo cáo mức sụt giảm chosen-log-prob cuối cùng cho DPO và BPO. BPO nên giữ được xác suất tuyệt đối của chosen cao hơn, hãy kiểm chứng điều này.

2. Sửa dữ liệu preference sao cho tất cả các cặp có strength bằng nhau. Trong sáu phương pháp, phương pháp nào robust nhất? Phương pháp nào bị suy giảm? Giải thích lợi thế của IPO trong trường hợp này.

3. Làm cho rejected response dài gấp đôi chosen trung bình. Không thay đổi gì khác, chỉ ra bằng số liệu việc DPO khai thác length và cách SimPO sửa điều này.

4. Rafailov và cộng sự (NeurIPS 2024) khẳng định DAA over-optimize. Tái tạo một phiên bản đơn giản hóa (single-point version): vẽ KL divergence giữa chosen và rejected, quan sát hiện tượng over-optimization của DPO khi beta lớn.

5. Đọc abstract của bài báo BPO (OpenReview b97EwMUWu7). Viết ra correction một dòng mà BPO thêm vào DPO. Đối chiếu với phần implementation trong `code/main.py`.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| DPO | "RLHF không cần reward model" | Loss được suy ra từ nghiệm tối ưu closed-form của RLHF; chỉ phụ thuộc tham số policy |
| Implicit reward | "log-ratio" | `beta * log(pi(y\|x) / pi_ref(y\|x))`, reward mà DPO ngầm định |
| IPO | "DPO bị chặn (bounded)" | Thay log-sigmoid bằng identity; implicit reward gap bị chặn trên bởi `1/(2 beta)` |
| KTO | "DPO unpaired" | Utility theo prospect theory trên nhãn đơn lẻ, có loss aversion |
| SimPO | "DPO không cần reference" | Log-likelihood chuẩn hóa theo độ dài cộng margin; không cần reference policy |
| ORPO | "DPO một giai đoạn" | NLL cộng số hạng preference odds-ratio; huấn luyện từ base model chỉ trong một lượt |
| BPO | "DPO giữ nguyên chosen" | DPO cộng thêm phạt khi log-prob tuyệt đối của chosen response giảm |
| Degraded Chosen | "chosen bị tụt" | DPO làm giảm log-prob của chosen miễn là rejected giảm nhanh hơn |
| DAA | "direct alignment algorithm" | Bất kỳ phương pháp preference-loss nào bỏ qua RM tường minh |

## Đọc thêm

- [Rafailov và cộng sự, Direct Preference Optimization (NeurIPS 2023, arXiv:2305.18290)](https://arxiv.org/abs/2305.18290)
- [Azar và cộng sự, A General Theoretical Paradigm to Understand Learning from Human Preferences (AISTATS 2024, arXiv:2310.12036)](https://arxiv.org/abs/2310.12036), IPO
- [Ethayarajh và cộng sự, KTO: Model Alignment as Prospect Theoretic Optimization (arXiv:2402.01306)](https://arxiv.org/abs/2402.01306)
- [Meng, Xia, Chen, SimPO (NeurIPS 2024, arXiv:2405.14734)](https://arxiv.org/abs/2405.14734)
- [Hong, Lee, Thorne, ORPO (EMNLP 2024, arXiv:2403.07691)](https://arxiv.org/abs/2403.07691)
- [BPO, Behavior Preservation Optimization (ICLR 2026 OpenReview b97EwMUWu7)](https://openreview.net/forum?id=b97EwMUWu7)
- [Rafailov và cộng sự, Scaling Laws for RM Overoptimization in DAAs (NeurIPS 2024, arXiv:2406.02900)](https://arxiv.org/abs/2406.02900)
