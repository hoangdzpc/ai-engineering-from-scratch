# Swarm Optimization cho LLM (PSO, ACO)

> Tối ưu hóa lấy cảm hứng sinh học (bio-inspired optimization) đang trở lại trong thế giới LLM. **LMPSO** (arXiv:2504.09247) dùng PSO, trong đó velocity của mỗi particle là một prompt và LLM sinh ra candidate kế tiếp; cách này hoạt động tốt trên các output có cấu trúc tuần tự (biểu thức toán học, chương trình). **Model Swarms** (arXiv:2410.11163) coi mỗi LLM expert là một particle PSO trên một model-weight manifold và báo cáo mức cải thiện trung bình **13.3%** so với 12 baseline trên 9 dataset, chỉ với 200 instance. **SwarmPrompt** (ICAART 2025) kết hợp PSO với Grey Wolf để tối ưu prompt. **AMRO-S** (arXiv:2603.12933) là các "pheromone specialist" lấy cảm hứng từ ACO cho việc định tuyến (routing) multi-agent LLM, đạt **tốc độ nhanh gấp 4.7 lần**, có bằng chứng định tuyến diễn giải được (interpretable), và cơ chế cập nhật bất đồng bộ có kiểm soát chất lượng (quality-gated) tách rời quá trình inference khỏi quá trình học. Bài học này triển khai PSO trên không gian tham số prompt và ACO trên định tuyến agent, đo lường lý do các thuật toán cổ điển này phù hợp với thời đại LLM, và cả khi nào chúng không phù hợp.

**Type:** Learn + Build
**Languages:** Python (stdlib)
**Prerequisites:** Phase 16 · 09 (Parallel Swarm Networks), Phase 16 · 14 (Consensus and BFT)
**Time:** ~75 phút

## Problem

Bạn có một prompt đạt 62% trên bộ eval của task. Bạn muốn cải thiện nó. Cách làm ngây thơ nhất là chỉnh tay theo kiểu gradient-free, nhưng cách này không scale tốt. Reinforcement learning cần tín hiệu reward và đủ số lượt rollout để huấn luyện. Backprop qua prompt gần như không khả thi, vì prompt là một chuỗi rời rạc (discrete string), không phải tham số khả vi (differentiable).

Các thuật toán tối ưu hóa cổ điển lấy cảm hứng sinh học, PSO cho không gian tìm kiếm liên tục, ACO cho việc chọn đường đi (path selection), được thiết kế chính xác cho tình huống này: gradient-free, dựa trên quần thể (population-based), chi phí đánh giá mỗi lần thấp. Kết hợp chúng với LLM cho bước tìm kiếm gradient-free, bạn sẽ có một bộ tối ưu hóa thực tế đến bất ngờ.

Cùng một pattern như vậy áp dụng cho việc *định tuyến* (routing) agent trong hệ thống multi-agent. Một pheromone trail kiểu ACO ghi lại agent nào hoạt động tốt nhất với loại task nào, cho phép router khai thác trail đó, và pheromone sẽ suy giảm (decay) theo thời gian để các route có thể được tái khám phá.

## Concept

### Ôn lại PSO (Kennedy & Eberhart 1995)

Particle Swarm Optimization: một quần thể particle trong không gian tìm kiếm liên tục. Mỗi particle có vị trí `x_i` và velocity `v_i`. Mỗi vòng lặp:

```
v_i <- w * v_i + c1 * r1 * (p_best_i - x_i) + c2 * r2 * (g_best - x_i)
x_i <- x_i + v_i
evaluate fitness(x_i)
update p_best_i if improved
update g_best if global best
```

Trong đó `p_best` là giá trị tốt nhất của riêng particle đó, `g_best` là giá trị tốt nhất của toàn swarm, `w, c1, c2` là các trọng số inertia, cognitive và social, còn `r1, r2` là các hệ số ngẫu nhiên.

### PSO trên output của LLM, LMPSO

arXiv:2504.09247 điều chỉnh PSO cho các output có cấu trúc do LLM sinh ra (biểu thức toán học, chương trình). Mỗi particle là một candidate output. Velocity là một *prompt* mô tả cách chỉnh sửa output hiện tại theo hướng personal best hoặc global best. LLM sinh ra output mới từ prompt velocity đó. "Inertia" của velocity là một prompt kiểu như "hãy thay đổi từng chút một, tăng dần."

Cách này hoạt động tốt khi:
- Output có cấu trúc (parseable, có thể đánh giá được).
- Fitness được tính tự động (chạy test, tính toán số học).
- Population nhỏ (khoảng 10-30 particle) để tổng số lời gọi LLM vẫn ở mức kiểm soát được.

Nó không hoạt động tốt khi fitness cần con người review, vì chi phí mỗi vòng lặp trở nên quá cao.

### Model Swarms

arXiv:2410.11163 đưa PSO ra khỏi lớp output và vào thẳng lớp *model*. Mỗi "particle" là một LLM expert (tham số của model). Swarm di chuyển các tham số theo hướng tốt nhất tập thể thông qua một bước cập nhật gradient-free. Kết quả báo cáo: cải thiện trung bình 13.3% so với 12 baseline trên 9 dataset, chỉ với 200 instance mỗi vòng lặp.

Insight then chốt ở đây là các LLM expert model vốn đã nằm gần nhau trong một shared parameter manifold (adapter weight, LoRA delta). PSO trên subspace ít chiều này vừa rẻ vừa hiệu quả.

### Ôn lại ACO (Dorigo 1992)

Ant Colony Optimization: các con kiến di chuyển qua một đồ thị (graph); mỗi đường đi có một pheromone trail. Xác suất di chuyển của kiến được tính theo trọng số cường độ pheromone. Những con kiến hoàn thành nhiệm vụ sẽ để lại pheromone tỉ lệ thuận với chất lượng lời giải. Pheromone suy giảm theo thời gian.

### AMRO-S, ACO cho định tuyến agent

arXiv:2603.12933 dùng ACO cho việc định tuyến multi-agent. Mỗi loại task là một "điểm đến", mỗi agent là một route khả dĩ. Pheromone tăng cường các route tạo ra output tốt. Các đóng góp chính:

- **Bằng chứng định tuyến diễn giải được.** Cường độ pheromone là một tín hiệu con người có thể đọc hiểu.
- **Cập nhật bất đồng bộ có kiểm soát chất lượng.** Pheromone chỉ được cập nhật sau khi các kiểm tra chất lượng (quality check) đạt yêu cầu, tách rời inference khỏi quá trình học.
- **Tốc độ nhanh gấp 4.7 lần** trên benchmark định tuyến multi-agent.

Cổng kiểm soát chất lượng (quality gate) rất quan trọng: nếu không có nó, các agent nhanh nhưng sai vẫn sẽ tích lũy pheromone, khiến hệ thống bị khóa cứng vào các route tồi.

### Khi nào nên dùng PSO / ACO cho LLM

**Dùng PSO khi:**
- Không gian tìm kiếm liên tục hoặc ánh xạ được sang các tham số liên tục (prompt embedding, LoRA weight, tham số sinh số).
- Fitness rẻ và tự động.
- Population có thể nhỏ (10-30).

**Dùng ACO khi:**
- Bạn có bài toán định tuyến hoặc chọn đường đi.
- Các quyết định được củng cố dần theo thời gian (cùng loại task quay lại nhiều lần).
- Bạn cần bằng chứng diễn giải được cho các quyết định định tuyến.

**Không dùng cả hai khi:**
- Fitness cần con người review (quá tốn kém cho mỗi vòng lặp).
- Không gian tìm kiếm rời rạc và tổ hợp theo cách mà PSO không xử lý được (dùng genetic algorithm thay thế).
- Các quyết định real-time cần độ trễ (latency) nghiêm ngặt (PSO/ACO hội tụ chậm hơn so với các heuristic một lượt).

### Vì sao bio-inspired vẫn thắng

Các phương pháp dựa trên gradient cần tín hiệu khả vi. Output của LLM và các quyết định định tuyến không dễ khả vi. Các phương pháp pseudo-gradient (router học bằng reinforcement, bộ tinh chỉnh prompt kiểu DPO) vẫn hoạt động nhưng cần huấn luyện tốn kém.

PSO và ACO chỉ cần một hàm *evaluator*. Nếu bạn có thể chấm điểm một candidate output hay một quyết định định tuyến, bạn có thể tối ưu hóa trên không gian đó. Điều này khiến ngưỡng để áp dụng được thấp hơn rất nhiều.

### Giới hạn thực tế

- **Ngân sách population.** N particle x T vòng lặp x chi phí mỗi lần eval. Với LLM eval khoảng $0.02 mỗi lời gọi, một PSO với 20 particle chạy 50 vòng lặp tốn khoảng $20. Hãy lập kế hoạch phù hợp.
- **Khám phá so với khai thác (exploration vs exploitation).** Tốc độ suy giảm pheromone và inertia của PSO có sự đánh đổi; suy giảm quá nhanh sẽ khiến quên mất các lời giải, quá chậm sẽ khiến kẹt ở các local optima ban đầu.
- **Trôi dạt thảm khốc (catastrophic drift).** Cả hai thuật toán có thể hội tụ rồi lại phân kỳ nếu fitness landscape thay đổi (phân phối dữ liệu mới). Hãy theo dõi độ ổn định của best-fitness.

## Build It

`code/main.py` triển khai:

- `LMPSO`, PSO trên các tham số prompt dạng số (temperature, trọng số top_k). "Sinh LLM" của mỗi particle được mô phỏng bằng một hàm fitness được viết sẵn (scripted). Chạy thuật toán trong 30 vòng lặp và cho thấy sự hội tụ của g_best.
- `AMRO_S`, định tuyến kiểu ACO. 3 agent, 4 loại task, ma trận pheromone, 100 task được định tuyến. In ra phân phối (loại task → lựa chọn agent) theo thời gian để cho thấy quá trình hình thành trail.
- So sánh: định tuyến ngẫu nhiên so với định tuyến ACO trên cùng một luồng task. Đo lường chất lượng và độ trễ.

Chạy:

```
python3 code/main.py
```

Output kỳ vọng:
- LMPSO: fitness của g_best cải thiện từ ngẫu nhiên đến gần tối ưu qua 30 vòng lặp.
- AMRO-S: bảng pheromone ổn định về đúng agent cho từng loại task; định tuyến ACO vượt trội hơn định tuyến ngẫu nhiên khoảng 30-40% về chất lượng và cũng giảm độ trễ (ít lần retry hơn).

## Use It

`outputs/skill-swarm-optimizer.md` giúp lựa chọn giữa PSO, ACO, genetic algorithm, và các bộ tối ưu hóa dựa trên gradient cho các bài toán tối ưu hóa LLM / agent.

## Ship It

- **Bắt đầu nhỏ.** 10-20 particle, 20-50 vòng lặp. Chỉ mở rộng quy mô nếu đường cong hội tụ cho thấy lợi ích rõ ràng.
- **Ghi log pheromone hoặc g_best theo từng vòng lặp.** Việc debug các bộ tối ưu hóa swarm mà không có trail để theo dõi là rất khổ sở.
- **Kiểm soát chất lượng khi cập nhật (quality-gate).** Đặc biệt với định tuyến ACO: các agent nhanh nhưng sai không được phép tích lũy pheromone.
- **Reset decay khi phân phối thay đổi.** Khi phân phối eval của bạn thay đổi, các pheromone cũ đã trở nên lỗi thời; hãy reset hoặc tăng gấp đôi tốc độ decay tạm thời.
- **Giới hạn chi phí mỗi vòng lặp.** Xuất ra một chỉ số cost-per-iteration. Một PSO tốn $500 mỗi vòng lặp mà chỉ tăng 0.5% thì không thể đưa vào sản xuất được.

## Exercises

1. Chạy `code/main.py`. Quan sát sự hội tụ của LMPSO. Thay đổi kích thước population 5, 10, 20, 50. Ở kích thước nào thì thời gian hội tụ (time-to-converge) bão hòa?
2. Triển khai một thử nghiệm "catastrophic drift": sau vòng lặp 30, thay đổi hàm fitness. PSO thích nghi nhanh đến mức nào? Việc reset `p_best` có giúp ích không?
3. Thêm một quality gate vào AMRO-S: chỉ deposit pheromone với các lần chạy có eval score > 0.7. Điều này thay đổi sự hội tụ như thế nào so với phiên bản không có gate?
4. Đọc LMPSO (arXiv:2504.09247). Ánh xạ khái niệm "velocity as a prompt" của paper trở lại velocity dạng số của bạn. Điều gì bị mất đi trong quá trình mô phỏng và điều gì được giữ lại?
5. Đọc AMRO-S (arXiv:2603.12933). Triển khai "inference fast-path" tách rời với cập nhật pheromone bất đồng bộ. Điều này thay đổi độ trễ hệ thống như thế nào dưới tải liên tục (sustained load)?

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|------------------------|
| PSO | "Particle Swarm Optimization" | Kennedy-Eberhart 1995. Bộ tối ưu hóa gradient-free dựa trên quần thể (population-based). |
| ACO | "Ant Colony Optimization" | Dorigo 1992. Tối ưu hóa đường đi/route thông qua pheromone trail. |
| LMPSO | "PSO with LLM generation" | arXiv:2504.09247. Velocity là một prompt; LLM sinh ra các candidate. |
| Model Swarms | "PSO on expert weights" | arXiv:2410.11163. Cập nhật gradient-free trên subspace tham số của model. |
| AMRO-S | "ACO for agent routing" | arXiv:2603.12933. Ma trận pheromone theo loại task x agent. |
| p_best / g_best | "Personal / global best" | Lời giải tốt nhất của từng particle và của toàn swarm tìm được cho đến nay. |
| Pheromone | "Routing memory" | Cường độ trên một cạnh (edge); suy giảm theo thời gian; được deposit khi chất lượng đạt yêu cầu. |
| Quality-gated update | "Only learn from good runs" | Việc deposit pheromone được điều kiện hóa theo kiểm tra chất lượng. |
| Catastrophic drift | "Distribution shift" | Fitness landscape thay đổi; các p_best và pheromone cũ trở nên lỗi thời. |

## Further Reading

- [Kennedy & Eberhart, Particle Swarm Optimization](https://ieeexplore.ieee.org/document/488968), paper PSO gốc năm 1995
- [Dorigo, Ant Colony Optimization](https://www.aco-metaheuristic.org/about.html), nền tảng ACO năm 1992
- [LMPSO, Language Model Particle Swarm Optimization](https://arxiv.org/abs/2504.09247), PSO cho output có cấu trúc của LLM
- [Model Swarms, gradient-free LLM expert optimization](https://arxiv.org/abs/2410.11163), PSO trên subspace model-weight
- [AMRO-S, ant-colony multi-agent routing](https://arxiv.org/abs/2603.12933), định tuyến theo pheromone kèm quality gate
