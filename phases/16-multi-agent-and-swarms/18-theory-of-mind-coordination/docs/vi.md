# Theory of Mind và Coordination Nổi Sinh (Emergent Coordination)

> Li et al. (arXiv:2310.10701) cho thấy các LLM agent trong một trò chơi văn bản hợp tác thể hiện **Theory of Mind (ToM) bậc cao nổi sinh** (emergent high-order Theory of Mind), tức là khả năng suy luận về việc một agent tin agent thứ ba tin điều gì, nhưng lại thất bại trong lập kế hoạch dài hạn (long-horizon planning) do giới hạn quản lý context và hallucination. Riedl (arXiv:2510.05174) đo lường "higher-order synergy" trên một quần thể agent và phát hiện rằng **chỉ** điều kiện có ToM-prompt mới tạo ra sự phân hóa gắn với danh tính (identity-linked differentiation) và tính bổ trợ hướng mục tiêu (goal-directed complementarity); các LLM có năng lực thấp hơn chỉ cho thấy sự nổi sinh giả tạo (spurious emergence). Nói cách khác, coordination nổi sinh phụ thuộc vào prompt và phụ thuộc vào model, không phải tự nhiên mà có. Bài học này xây dựng một ToM-aware agent tối giản, chạy một task hợp tác có và không có ToM prompting, rồi đo chênh lệch coordination theo protocol của Riedl 2025.

**Loại:** Học + Thực hành
**Ngôn ngữ:** Python (thư viện chuẩn)
**Kiến thức nền:** Phase 16 · 07 (Society of Mind và Debate), Phase 16 · 17 (Generative Agents)
**Thời gian:** ~75 phút

## Vấn đề

Coordination đa agent thường trông như phép màu: các agent tự chia việc, đoán trước ý đồ của nhau, tránh trùng lặp công việc. Nhưng phần lớn "emergence" này thực ra chỉ là sản phẩm của prompt engineering, ai đó đã bảo các agent "hãy phối hợp với nhau". Bỏ prompt đó đi, coordination cũng biến mất theo.

Phát hiện của Riedl năm 2025 khắt khe hơn: trong điều kiện được kiểm soát chặt, coordination chỉ nổi sinh khi các agent được prompt để suy luận về **tâm trí của agent khác** (ToM). Không có ToM prompt, ngay cả các model mạnh cũng chỉ cho ra các pattern coordination không đứng vững trước kiểm định thống kê. Điều này quan trọng với sản xuất thực tế: nhiều đội ngũ ra mắt tính năng "multi-agent coordination" nhưng thực chất phụ thuộc hoàn toàn vào prompt và rất dễ vỡ.

Bài học này coi ToM như một năng lực cụ thể (suy luận về niềm tin về niềm tin), xây dựng một ToM-aware agent tối giản, và đo xem coordination thật sự trông như thế nào so với "lớp áo" prompt dressing.

## Khái niệm

### ToM nghĩa là gì

Tâm lý học phát triển: một đứa trẻ 3 tuổi nghĩ rằng thế giới nội tâm của ai cũng giống mình. Một đứa trẻ 5 tuổi hiểu rằng người khác có thể có niềm tin khác mình. Một đứa trẻ 7 tuổi có thể suy luận về niềm tin về niềm tin ("cô ấy nghĩ rằng tôi nghĩ quả bóng đang ở dưới cái ly"). Đây lần lượt là ToM bậc không, bậc một, và bậc hai.

Với LLM agent, các bậc ToM tương ứng như sau:

- **Bậc không (zeroth-order):** không có mô hình về người khác. Agent chỉ hành động dựa trên quan sát của chính mình.
- **Bậc một (first-order):** agent có một mô hình về niềm tin của mỗi agent khác. "Alice tin X."
- **Bậc hai (second-order):** agent mô hình hóa niềm tin theo kiểu đệ quy. "Alice tin rằng Bob tin X."

Li et al. 2023 phát hiện rằng ToM bậc một và bậc hai nổi sinh ở các LLM agent trong các trò chơi hợp tác, nhưng suy giảm khi horizon dài ra và khi giao tiếp không đáng tin cậy.

### Bài kiểm tra Sally-Anne, tóm tắt

Đây là một bài kiểm tra niềm tin sai (false-belief test) năm 1985: Sally bỏ một viên bi vào giỏ A rồi rời đi. Anne chuyển viên bi sang giỏ B. Khi Sally quay lại, cô ấy sẽ tìm ở đâu? Một đứa trẻ có ToM bậc một sẽ trả lời giỏ A (niềm tin của Sally khác với thực tế). Một đứa trẻ chưa có ToM sẽ trả lời giỏ B.

Các LLM thời GPT-4 vượt qua các bài test kiểu Sally-Anne khi câu hỏi được đặt ra đơn giản, rõ ràng. Chúng thất bại khi câu chuyện dài, bối cảnh thay đổi nhiều lần, hoặc câu hỏi được diễn đạt gián tiếp. Đó chính là thực trạng của ToM trong các LLM sản xuất vào năm 2026.

### Cách đo coordination của Riedl

Riedl (arXiv:2510.05174) xây dựng một bài test ở quy mô quần thể (population-scale): N agent, một mục tiêu hợp tác chung, các điều kiện prompt khác nhau. Đo:

1. **Phân hóa gắn với danh tính (identity-linked differentiation).** Các agent có phát triển sự khác biệt vai trò ổn định theo thời gian không?
2. **Tính bổ trợ hướng mục tiêu (goal-directed complementarity).** Hành động của các agent có bổ trợ cho nhau (mỗi agent lo một subtask khác nhau) thay vì trùng lặp không?
3. **Higher-order synergy.** Một thước đo thống kê xem liệu cả nhóm có đạt được điều mà không tập con nào của nhóm làm được không.

Kết quả: chỉ dưới điều kiện ToM prompt thì cả ba metric mới cho ra tín hiệu vượt baseline. Không có ToM prompting, các metric dao động gần mức ngẫu nhiên đối với các model có năng lực trung bình. Các model lớn thể hiện một chút coordination ngay cả khi không có ToM prompting rõ ràng, nhưng hiệu ứng đó nhỏ hơn nhiều so với khi có prompting tường minh.

### Ảo giác coordination (coordination illusion)

Khi không có kiểm định thống kê, "coordination nổi sinh" trong các bản demo thường chỉ phản ánh:

- Prompt engineering cài sẵn coordination vào (system prompt nói "hãy làm việc cùng nhau").
- Thiên kiến quan sát viên (observer bias, ta nhìn thấy pattern mà ta kỳ vọng).
- Chọn lọc hậu kỳ các lần chạy thành công (post-hoc selection).

Các hệ thống sản xuất quảng cáo "emergent coordination" mà không có tín hiệu đo lường được nên bị coi là marketing thuần túy. Phải đo trước khi tuyên bố.

### Một ToM-aware agent tối giản

Cấu trúc:

```
agent state:
  own_beliefs:    {facts the agent believes}
  other_models:   {other_agent_id -> {beliefs_the_agent_attributes_to_them}}
  actions_last_N: [history of others' actions]

observation update:
  - update own_beliefs from direct observation
  - update other_models[agent_id] from their action + prior beliefs

action selection:
  - enumerate candidate actions
  - for each, predict what each other agent will do next given their modeled beliefs
  - pick action that maximizes joint outcome under those predictions
```

Thuộc tính `other_models` chính là trạng thái ToM. ToM bậc một chỉ giữ một tầng. ToM bậc hai thêm `other_models[i][other_models_of_j]`, tức là "tôi nghĩ agent i nghĩ agent j tin điều gì."

### Vì sao long-horizon gây hại

Li et al. ghi nhận: giới hạn context khiến các agent quên mất niềm tin nào thuộc về ai. Hallucination thêm các niềm tin sai vào mô hình về agent khác. Cả hai đều tạo ra lỗi kiểu "tôi tưởng anh ta nghĩ X" và các lỗi này tích lũy dần theo thời gian.

Các biện pháp giảm thiểu được ghi trong paper và trong các nghiên cứu tiếp nối 2024-2026:

- **Đặt tường minh trạng thái ToM trong prompt.** Định dạng có cấu trúc: `{agent_id: belief_list}`. Việc này buộc quá trình truy xuất phải giữ đúng liên kết danh tính, niềm tin.
- **Chuỗi suy luận ngắn hơn.** Càng ít lượt cập nhật ToM mỗi turn thì càng giảm hallucination tích lũy.
- **Kho lưu trữ ToM bên ngoài (external ToM store).** Duy trì mô hình bên ngoài context của LLM, chỉ chèn phần liên quan vào mỗi turn.

### ToM thất bại ở đâu trong sản xuất thực tế

- **Bối cảnh đối kháng (adversarial settings).** Các agent có ToM tốt lại dễ bị thao túng hơn (đối phương có thể mô hình hóa việc bạn mô hình hóa họ, rồi khai thác điều đó).
- **Đội hình không đồng nhất (heterogeneous teams).** Khi các model khác nhau, mô hình ToM hiệu quả với đối thủ này không tổng quát hóa sang đối thủ khác.
- **Các task phụ thuộc vào ground-truth.** ToM là về niềm tin, còn nếu độ đúng phụ thuộc vào sự kiện thực tế thì ToM có thể trở thành yếu tố gây xao lãng.

### Coordination bạn thực sự có thể đo được

Ba tín hiệu thực tế cho biết coordination của một đội là thật chứ không phải chỉ là "lớp áo" prompt:

1. **Tính bổ trợ theo thời gian (complementarity over time).** Trong một task nhiều turn, hành động của các agent có bao phủ các subtask rời rạc nhau không?
2. **Sự đoán trước (anticipation).** Hành động của agent A ở turn T+1 có phụ thuộc vào một dự đoán về hành động của B ở turn T+2, và dự đoán đó hóa ra đúng không?
3. **Sự sửa sai (correction).** Khi A hiểu sai niềm tin của B ở turn T, A có sửa lại được vào turn T+2 không?

Những điều này đo được trong một hệ thống đa agent có log đầy đủ. Chúng là phiên bản thực chất của câu chuyện "coordination".

## Thực hành

`code/main.py` triển khai:

- `ToMAgent`, theo dõi niềm tin của chính mình và mô hình niềm tin cho từng agent khác.
- Một task hợp tác: ba agent phải thu thập ba token từ ba hộp; mỗi hộp chỉ chứa một token. Các agent không thể giao tiếp với nhau; chúng phải suy ra ý đồ từ hành động của nhau.
- Hai cấu hình: `zeroth_order` (không ToM) và `first_order` (ToM với mô hình niềm tin một tầng).
- Đo lường qua 200 lần thử ngẫu nhiên: tỷ lệ hoàn thành, tỷ lệ trùng lặp (hai agent nhắm cùng một hộp), số turn trung bình để hoàn thành.

Chạy:

```
python3 code/main.py
```

Kết quả kỳ vọng: các agent bậc không (zeroth-order) trùng lặp công việc ở tỷ lệ ~35% và hoàn thành ~60% số lần thử trong 10 turn. Các agent ToM bậc một trùng lặp chỉ ~5% và hoàn thành ~95%. Chênh lệch này chính là hiệu ứng coordination có thể đo được.

## Ứng dụng

`outputs/skill-tom-auditor.md` là một skill dùng để kiểm toán tuyên bố "emergent coordination" của một hệ thống đa agent. Skill này kiểm tra prompt dressing, ý nghĩa thống kê so với nhóm đối chứng (control), và tính bổ trợ đã được đo lường.

## Triển khai

Checklist cho các tuyên bố coordination:

- **Điều kiện đối chứng (control condition).** Một phiên bản hệ thống của bạn không có coordination prompt. Đo cả hai.
- **Kiểm định thống kê.** Chênh lệch giữa hệ thống và control có ý nghĩa ở mức `p < 0.05` trên metric của bạn không?
- **Thước đo tính bổ trợ.** Đo mức độ rời rạc của hành động theo thời gian (action-disjointness over time), không chỉ dựa vào kết quả cuối cùng.
- **Log các trường hợp thất bại.** Khi các agent phối hợp sai, trạng thái ToM lúc đó trông như thế nào?
- **Công bố về năng lực model.** Nếu hiệu ứng biến mất trên các model nhỏ hơn, hãy nói rõ điều đó.

## Bài tập

1. Chạy `code/main.py`. Xác nhận ToM bậc một giảm tỷ lệ trùng lặp khoảng 7 lần. Khoảng cách này có còn giữ nguyên khi bạn mở rộng lên 5 agent và 5 hộp không?
2. Triển khai ToM bậc hai (agent A mô hình hóa việc B nghĩ gì về C). Nó có cải thiện so với bậc một không? Trên những task nào?
3. Chèn một **hallucination** vào trạng thái ToM: ngẫu nhiên đảo ngược một niềm tin mỗi turn. Điều này làm giảm hiệu suất ToM bậc một bao nhiêu?
4. Đọc Li et al. (arXiv:2310.10701). Tái hiện lại phát hiện "suy giảm theo long-horizon": khi số turn tăng từ 10 lên 30, hiệu suất ToM bậc một của bạn thay đổi ra sao?
5. Đọc Riedl 2025 (arXiv:2510.05174). Triển khai thống kê higher-order synergy trên log mô phỏng của bạn. Hiệu ứng này có xuất hiện khi không có điều kiện ToM prompt không?

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Theory of Mind | "Hiểu tâm trí người khác" | Khả năng mô hình hóa niềm tin của một agent khác. Có bậc (0, 1, 2+). |
| Sally-Anne test | "Bài test niềm tin sai" | Tâm lý học phát triển năm 1985; LLM vượt qua phiên bản đơn giản, thất bại ở phiên bản phức tạp. |
| First-order ToM | "A tin X" | Mô hình hóa niềm tin của một agent khác về sự kiện. |
| Second-order ToM | "A tin rằng B tin X" | Mô hình hóa đệ quy sâu thêm một tầng. |
| Identity-linked differentiation | "Vai trò ổn định theo thời gian" | Metric của Riedl: vai trò được duy trì, không phải ngẫu nhiên. |
| Goal-directed complementarity | "Hành động rời rạc" | Các agent nhắm vào các subtask khác nhau, không phải cùng một subtask. |
| Higher-order synergy | "Cả nhóm vượt trội hơn bất kỳ tập con nào" | Thước đo thống kê của Riedl cho coordination thực sự. |
| Coordination illusion | "Trông có vẻ phối hợp" | Vẻ ngoài coordination được "khoác áo" bởi prompt mà không có tín hiệu đo lường được. |

## Đọc thêm

- [Li et al., Theory of Mind for Multi-Agent Collaboration via Large Language Models](https://arxiv.org/abs/2310.10701), ToM nổi sinh trong các trò chơi hợp tác; các kiểu thất bại ở long-horizon
- [Riedl, Emergent Coordination in Multi-Agent Language Models](https://arxiv.org/abs/2510.05174), đo lường ở quy mô quần thể; ToM prompting là điều kiện then chốt
- [Premack & Woodruff, Does the chimpanzee have a theory of mind?](https://www.cambridge.org/core/journals/behavioral-and-brain-sciences/article/does-the-chimpanzee-have-a-theory-of-mind/1E96B02CD9850E69AF20F81FA7EB3595), nguồn gốc năm 1978 của khái niệm ToM
- [Baron-Cohen, Leslie, Frith, Does the autistic child have a theory of mind?](https://www.cambridge.org/core/journals/behavioral-and-brain-sciences/article/does-the-autistic-child-have-a-theory-of-mind/), bài báo Sally-Anne (1985)
