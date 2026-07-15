# MARL — MADDPG, QMIX, MAPPO

> Di sản reinforcement-learning của phối hợp multi-agent, vẫn còn ảnh hưởng đến các hệ thống LLM-agent năm 2026. **MADDPG** (Lowe và cộng sự, NeurIPS 2017, arXiv:1706.02275) giới thiệu Centralized Training, Decentralized Execution (CTDE): mỗi critic nhìn thấy trạng thái và hành động của tất cả các agent trong lúc training; ở thời điểm test chỉ các actor cục bộ chạy. Áp dụng được cho cả setting hợp tác (cooperative), cạnh tranh (competitive), và hỗn hợp (mixed). **QMIX** (Rashid và cộng sự, ICML 2018, arXiv:1803.11485) là value-decomposition với một mixing network đơn điệu (monotonic); các Q của từng agent kết hợp thành joint Q sao cho `argmax` phân rã gọn gàng, chiếm ưu thế trên StarCraft Multi-Agent Challenge (SMAC). **MAPPO** (Yu và cộng sự, NeurIPS 2022, arXiv:2103.01955) là PPO với một centralized value function; "hiệu quả đến bất ngờ" trên particle-world, SMAC, Google Research Football, Hanabi mà chỉ cần tinh chỉnh (tuning) tối thiểu. Ba thuật toán này là nền tảng cho việc train các policy cho các nhóm agent phải hành động phân tán (decentralized). MAPPO là **baseline MARL hợp tác mặc định của năm 2026**. Bài học này xây dựng từng thuật toán từ một grid-world đồ chơi nhỏ và khắc sâu ba ý tưởng này trước khi động đến việc train LLM-agent.

**Loại:** Học (Learn)
**Ngôn ngữ:** Python (thư viện chuẩn, cài đặt nhỏ không dùng NumPy)
**Kiến thức nền:** Phase 09 (Reinforcement Learning), Phase 16 · 09 (Parallel Swarm Networks)
**Thời gian:** ~90 phút

## Vấn đề

Các hệ thống LLM-agent ngày càng train policy cho việc phối hợp giữa các agent: khi nào nhường (defer), khi nào hành động, gọi peer nào. Mảng lý thuyết chỉ ra cách train các policy như vậy là Multi-Agent Reinforcement Learning (MARL), ra đời trước làn sóng LLM và có một tập nhỏ các thuật toán chiếm ưu thế.

Đọc paper MARL mà không có vốn từ vựng về pattern thì rất khó chịu. Centralized training with decentralized execution (CTDE), value decomposition, và centralized critic không phải là thuật ngữ hoa mỹ, chúng là các câu trả lời cụ thể cho các vấn đề cụ thể:

- Independent RL (mỗi agent tự học một mình) là non-stationary (không tĩnh) xét từ góc nhìn của từng agent. Không tốt.
- Centralized RL (một agent điều khiển tất cả) không mở rộng được (scale) và vi phạm ràng buộc về thực thi (execution).
- CTDE lấy được cái tốt nhất của cả hai: train với thông tin toàn cục, deploy với policy cục bộ.

## Khái niệm

### Ba môi trường mà các paper sử dụng

- **Particle World (multi-agent particle env).** Vật lý 2D đơn giản với các task hợp tác/cạnh tranh. Testbed gốc của MADDPG.
- **StarCraft Multi-Agent Challenge (SMAC).** Quản lý vi mô hợp tác (cooperative micro-management), quan sát một phần (partial observation). Testbed của QMIX. Hành động rời rạc, trạng thái liên tục.
- **Google Research Football, Hanabi, MPE.** Các baseline của MAPPO.

Các môi trường khác nhau có kiểu hành động/quan sát khác nhau. Các thuật toán được chọn tương ứng.

### MADDPG (2017), pattern CTDE

Mỗi agent `i` có một actor `mu_i(o_i)` ánh xạ quan sát của riêng nó thành hành động. Mỗi agent cũng có một critic `Q_i(x, a_1, ..., a_n)` nhìn thấy tất cả quan sát và tất cả hành động trong lúc train. Actor được cập nhật bằng policy gradient dựa trên đánh giá của critic.

```
actor update:    grad_theta_i J = E[grad_theta mu_i(o_i) * grad_a_i Q_i(x, a_1..n) at a_i=mu_i(o_i)]
critic update:   TD on Q_i(x, a_1..n) given next-state joint estimate
```

Tại sao dùng CTDE: ở thời điểm train, ta biết hành động của mọi người; ta dùng thông tin đó để giảm phương sai (variance) trong mỗi critic. Ở thời điểm deploy, mỗi agent chỉ nhìn thấy `o_i` và gọi `mu_i(o_i)`.

Chế độ thất bại (failure mode): critic phình to theo số agent N (đầu vào bao gồm tất cả hành động). Không mở rộng được quá khoảng 10 agent nếu không có xấp xỉ (approximation).

### QMIX (2018), value decomposition

Chỉ dùng cho hợp tác (cooperative). Reward toàn cục là tổng của một hàm đơn điệu (monotone) của các Q-value từng agent:

```
Q_tot(tau, a) = f(Q_1(tau_1, a_1), ..., Q_n(tau_n, a_n)),   df/dQ_i >= 0
```

Tính đơn điệu đảm bảo `argmax_a Q_tot` có thể được tính bằng cách mỗi agent tự chọn `argmax_{a_i} Q_i` một cách độc lập. Đó **chính xác là thuộc tính thực thi phân tán (decentralized execution)** mà bạn cần. Ở thời điểm train, một mixing network tạo ra `Q_tot` từ các Q của từng agent.

Tại sao QMIX thắng trên SMAC: quản lý vi mô StarCraft hợp tác có các agent đồng nhất (homogeneous), quan sát cục bộ, reward toàn cục, phù hợp hoàn hảo cho value decomposition.

Chế độ thất bại: ràng buộc đơn điệu khá gò bó; một số task có cấu trúc reward không thể phân rã đơn điệu được (một agent hy sinh vì lợi ích chung của cả đội). Các phần mở rộng (QTRAN, QPLEX) nới lỏng ràng buộc này.

### MAPPO (2022), lựa chọn mặc định bị bỏ quên

Multi-Agent PPO: PPO với một centralized value function. Mỗi agent có policy riêng; tất cả agent chia sẻ (hoặc có riêng từng agent) value function nhìn thấy toàn bộ trạng thái. Yu và cộng sự (2022) đã benchmark MAPPO so với MADDPG, QMIX, và các phần mở rộng của chúng trên năm benchmark và phát hiện:

- MAPPO ngang bằng hoặc vượt trội hơn các phương pháp MARL off-policy trên particle-world, SMAC, Google Research Football, Hanabi, MPE.
- Chỉ cần tinh chỉnh hyperparameter ở mức tối thiểu.
- Training ổn định; tái lập được (reproducible) trên nhiều seed khác nhau.

Cộng đồng đã đánh giá thấp on-policy MARL cho đến khi paper này ra đời. Năm 2026, MAPPO là baseline mặc định cho MARL hợp tác; bất kỳ phương pháp mới nào cũng phải vượt qua nó.

### Tại sao kỹ sư LLM-agent nên quan tâm

Ba ứng dụng trực tiếp:

1. **Train router.** Một meta-agent chọn sub-agent nào xử lý một task. Đây là bài toán MARL với N sub-agent phân tán và một router tập trung. MAPPO phù hợp.
2. **Sự nổi lên của vai trò (role emergence).** Trong các mô phỏng generative-agent, việc train agent để tự nhận các vai trò bổ trợ lẫn nhau theo thời gian thực chất là bài toán MARL trá hình. Value decomposition kiểu QMIX ép buộc sự bổ trợ lẫn nhau ngay từ cấu trúc.
3. **Sử dụng công cụ đa agent.** Khi các agent chia sẻ công cụ và cạnh tranh ngân sách, việc train chúng qua CTDE tạo ra các policy cục bộ có thể deploy được và tôn trọng ràng buộc tài nguyên.

Lưu ý thực tế: năm 2026, phần lớn hệ thống LLM-agent production prompt hóa policy của họ thay vì train chúng. MARL chỉ có giá trị khi bạn có (a) nhiều dữ liệu tương tác, (b) một tín hiệu reward rõ ràng, và (c) sẵn sàng đầu tư vào hạ tầng training.

### CTDE như một pattern thiết kế vượt ra ngoài RL

Ngay cả khi không train, CTDE vẫn là một pattern kiến trúc hữu ích:

- Trong quá trình *thiết kế*, giả định toàn đội có tầm nhìn đầy đủ (full team visibility).
- Ở *runtime*, thực thi phân tán (decentralized execution): mỗi agent chỉ nhìn thấy `o_i`.

Pattern này buộc bạn phải giữ trạng thái của từng agent rõ ràng (explicit) và suy nghĩ về việc quan sát một phần (partial observability) ngay từ đầu. Nhiều hệ thống multi-agent production ngầm giả định trạng thái được chia sẻ ở khắp mọi nơi, kỷ luật CTDE ngăn chặn điều đó.

### Vấn đề non-stationarity

Khi nhiều agent học đồng thời, môi trường của mỗi agent (bao gồm cả policy của các agent khác) trở nên non-stationary (không tĩnh). Các chứng minh RL đơn-agent cổ điển bị phá vỡ. Các thuật toán MARL trong bài học này đều giải quyết vấn đề này:

- MADDPG: critic toàn cục nhìn thấy tất cả hành động, nên ước lượng giá trị của nó là stationary (tĩnh).
- QMIX: value decomposition chuyển việc học sang không gian joint-Q, nơi tính tối ưu được định nghĩa rõ ràng.
- MAPPO: centralized value function làm giảm phương sai gây ra bởi thay đổi policy của các agent khác.

Trong hệ thống LLM-agent, non-stationarity biểu hiện dưới dạng "agent của tôi hoạt động tốt tháng trước, giờ agent khác ở phía trước thay đổi, agent của tôi bắt đầu hoạt động sai." Train MARL với CTDE là cách khắc phục có nguyên tắc; các cách khắc phục ở mức prompt nhanh hơn nhưng kém bền vững hơn.

### Bài học này KHÔNG bao gồm những gì

Train các network thực sự là chủ đề của Phase 09. Bài học này xây dựng các phiên bản policy được viết kịch bản sẵn (scripted-policy) để minh họa các pattern CTDE, value-decomposition, và centralized-value mà không cần cập nhật gradient. Mục tiêu là thấm nhuần các pattern trước khi bạn dùng đến một thư viện MARL đầy đủ (PyMARL, MARLlib, RLlib multi-agent).

## Xây dựng

`code/main.py` cài đặt ba minh họa pattern, tất cả trên một grid-world hợp tác 2-agent nhỏ:

- Môi trường: 2 agent trên lưới 4x4, một viên mồi (reward pellet). Reward = 1 nếu bất kỳ agent nào đến được viên mồi; task kết thúc.
- `IndependentAgents`, mỗi agent coi các agent khác là môi trường. Baseline.
- `MADDPGStyle`, critic tập trung tính một giá trị chung (joint value); policy của actor cập nhật dựa trên đó. Cải thiện policy theo kịch bản.
- `QMIXStyle`, value decomposition với một mixer đơn điệu.
- `MAPPOStyle`, centralized value function; policy cập nhật dựa trên baseline chung.

Cả bốn cách đều chạy cùng các episode và báo cáo số bước trung bình đến đích (average steps-to-goal). Các biến thể CTDE hội tụ về đường đi ngắn hơn so với baseline độc lập.

Chạy:

```
python3 code/main.py
```

Kết quả kỳ vọng: các agent độc lập mất trung bình ~6 bước; các biến thể CTDE hội tụ về khoảng ~3.5 bước (tối ưu cho lưới 4x4 là 3). Sự khác biệt giữa các pattern thể hiện rõ dù chỉ dùng policy theo kịch bản.

## Sử dụng

`outputs/skill-marl-picker.md` là một skill chọn thuật toán MARL phù hợp cho một task multi-agent cho trước: hợp tác so với cạnh tranh, đồng nhất so với không đồng nhất, kiểu action-space, quy mô, tín hiệu reward.

## Đưa vào thực tế (Ship It)

MARL trong production là hiếm gặp. Khi bạn thực sự dùng nó:

- **Bắt đầu với MAPPO.** Paper 2022 đã thiết lập đây là baseline; tái lập nó trước tiên sẽ giúp tiết kiệm hàng tuần lãng phí chạy theo các phương pháp cầu kỳ hơn.
- **Ghi log toàn bộ luồng quan sát và hành động của mỗi agent.** Debug MARL mà không có trace theo từng agent thì gần như vô vọng.
- **Tách rời code training khỏi code thực thi.** CTDE là một kỷ luật; hãy để đường thực thi (execution path) thực sự chỉ nhìn thấy `o_i`.
- **Cảnh báo về reward shaping.** MARL cực kỳ nhạy cảm với thiết kế reward. Chỉ một lỗi phối hợp trong shaping và các agent sẽ học cách khai thác nó. Hãy chạy các bài test đối kháng (adversarial test).
- **Với LLM agent**, hãy cân nhắc các policy ở mức prompt trước. Chỉ đầu tư vào train MARL khi có đủ cả dữ liệu tương tác, tín hiệu reward, và hạ tầng.

## Bài tập

1. Chạy `code/main.py`. Đo khoảng cách steps-to-goal giữa agent độc lập và agent kiểu MAPPO. Khoảng cách này tăng hay giảm trên lưới 6x6?
2. Cài đặt một biến thể cạnh tranh: hai agent, một viên mồi, chỉ agent nào đến trước mới nhận được reward. Pattern nào xử lý cạnh tranh một cách gọn gàng? Theo lịch sử là MADDPG.
3. Đọc MADDPG (arXiv:1706.02275) Section 3. Cài đặt chính xác quy tắc cập nhật critic dưới dạng pseudocode bằng lời của riêng bạn.
4. Đọc MAPPO (arXiv:2103.01955). Tại sao các tác giả cho rằng centralized value kết hợp PPO vượt trội hơn MARL off-policy trên các benchmark của họ? Liệt kê ba luận điểm mạnh nhất.
5. Áp dụng CTDE như một pattern thiết kế cho một hệ thống LLM-agent giả định (ví dụ: research agent + summarizer + coder). Thông tin chung nào có sẵn ở thời điểm thiết kế mà không có sẵn ở runtime?

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| MARL | "Multi-Agent RL" | Reinforcement learning cho các hệ thống multi-agent. |
| CTDE | "Centralized Training, Decentralized Execution" | Train với thông tin toàn cục; deploy với policy cục bộ. |
| MADDPG | "Multi-Agent DDPG" | CTDE với critic của từng agent nhìn thấy tất cả quan sát và hành động. |
| QMIX | "Value decomposition" | Trộn đơn điệu (monotonic mixing) các Q của từng agent. Hợp tác. |
| MAPPO | "Multi-Agent PPO" | PPO với centralized value function. Baseline mặc định năm 2026. |
| Value decomposition | "Tổng các Q riêng lẻ" | Joint Q được biểu diễn dưới dạng một hàm đơn điệu của các Q từng agent. |
| Non-stationarity | "Mục tiêu di động" | Môi trường của mỗi agent thay đổi khi các agent khác học. Vấn đề cốt lõi của MARL. |
| On-policy / off-policy | "Học từ hiện tại / từ replay" | PPO là on-policy (MAPPO); DDPG và Q-learning là off-policy. |
| SMAC | "StarCraft Multi-Agent Challenge" | Benchmark quản lý vi mô hợp tác; sân nhà của QMIX. |

## Đọc thêm

- [Lowe và cộng sự, Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments](https://arxiv.org/abs/1706.02275), MADDPG, NeurIPS 2017
- [Rashid và cộng sự, QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning](https://arxiv.org/abs/1803.11485), QMIX, ICML 2018
- [Yu và cộng sự, The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955), MAPPO, NeurIPS 2022
- [Bài blog BAIR về MAPPO](https://bair.berkeley.edu/blog/2021/07/14/mappo/), cách trình bày dễ hiểu về kết quả MAPPO
- [Kho SMAC](https://github.com/oxwhirl/smac), StarCraft Multi-Agent Challenge
