# AlphaEvolve, Evolutionary Coding Agents

> Ghép một coding model hàng đầu với một evolutionary loop và một evaluator có thể kiểm tra bằng máy. Cho loop chạy đủ lâu. Nó tìm ra một thủ tục nhân ma trận phức 4x4 chỉ dùng 48 phép nhân vô hướng, cải tiến đầu tiên so với Strassen sau 56 năm. Nó cũng tìm ra một heuristic lập lịch Borg dùng trên toàn Google, giúp thu hồi khoảng 0.7% compute của cluster trong production. Kiến trúc ở đây cố tình đơn giản, nhàm chán. Chiến thắng đến từ sự chặt chẽ của evaluator.

**Loại:** Học
**Ngôn ngữ:** Python (thư viện chuẩn, evolutionary loop dạng toy)
**Điều kiện tiên quyết:** Phase 15 · 01 (khung tư duy long-horizon), Phase 15 · 02 (self-taught reasoning)
**Thời lượng:** ~60 phút

## Vấn Đề

Large language model có thể viết code. Evolutionary algorithm có thể tìm kiếm trên không gian code. Cả hai đã được thử riêng lẻ hàng chục năm nay, và cả hai đều gặp trần. Trần của LLM là confabulation (bịa đặt): model viết ra code nghe có vẻ hợp lý nhưng không làm đúng như nó tuyên bố. Trần của evolutionary search là chi phí tìm kiếm: các đột biến ngẫu nhiên trên cú pháp hiếm khi tạo ra chương trình biên dịch được, chứ đừng nói đến chương trình tốt hơn.

AlphaEvolve (Novikov và cộng sự, DeepMind, arXiv:2506.13131, tháng 6 năm 2025) kết hợp cả hai. LLM đề xuất các chỉnh sửa có mục tiêu vào một program database; một evaluator tự động chấm điểm từng biến thể; các biến thể điểm cao trở thành parent cho các thế hệ sau. LLM đảm nhận bước tốn kém là viết ra code hợp lý; evaluator bắt lỗi các confabulation. Loop chạy trong hàng giờ đến hàng tuần.

Các kết quả được báo cáo gồm: phép nhân ma trận phức 4x4 với 48 phép nhân vô hướng (giới hạn năm 1969 của Strassen là 49), một heuristic lập lịch Borg trong production của Google, cải thiện tốc độ FlashAttention kernel 32.5%, và cải thiện thông lượng huấn luyện Gemini.

Kiến trúc này hoạt động vì evaluator có thể kiểm tra bằng máy. Nó không hoạt động ở những nơi evaluator không đáp ứng được điều đó. Sự bất đối xứng này chính là bài học.

## Khái Niệm

### Vòng lặp

1. Bắt đầu từ một seed program `P_0` đúng nhưng chưa tối ưu.
2. Duy trì một database các chương trình biến thể, mỗi cái được evaluator chấm điểm.
3. Lấy mẫu một hoặc nhiều parent từ database (theo kiểu MAP-elites hoặc island-based).
4. Prompt LLM (Gemini Flash cho số lượng lớn candidate, Gemini Pro cho các trường hợp khó) để tạo ra một biến thể đã chỉnh sửa của parent.
5. Biên dịch, chạy, và đánh giá biến thể trên evaluator held-out.
6. Chèn vào database, đánh index theo điểm số và feature vector của nó.
7. Lặp lại.

Có hai chi tiết quan trọng. Thứ nhất, LLM được prompt với nhiều hơn chỉ chương trình parent, thường là một vài biến thể top từ database, cộng với chữ ký (signature) của evaluator, cộng với một mô tả ngắn về task. Việc của model là đề xuất một thay đổi có mục tiêu, có khả năng cải thiện điểm số. Thứ hai, database được cấu trúc (lưới MAP-elites, island-based) sao cho loop khám phá được sự đa dạng, chứ không chỉ chạy theo leader hiện tại.

### Điều gì khiến evaluator không thể thương lượng

Mọi chiến thắng của AlphaEvolve đều đến từ những domain nơi evaluator nhanh, deterministic, và khó bị "lách":

- **Thuật toán nhân ma trận**: một unit test nhân hai ma trận và kiểm tra tính bằng nhau bit-identically.
- **Heuristic lập lịch Borg**: một simulator cấp production replay lại tải lịch sử của cluster và đo lượng compute bị lãng phí.
- **FlashAttention kernel**: một correctness test cộng với một wall-clock benchmark trên phần cứng thật.
- **Thông lượng huấn luyện Gemini**: đo bằng GPU-seconds cho mỗi bước.

Trong mỗi trường hợp, evaluator bắt được nhóm lỗi mà LLM lẽ ra sẽ chiếm ưu thế nếu không có nó: các tuyên bố correctness bịa đặt, các tuyên bố performance biến mất khi chạy trên phần cứng thật, và các lỗi edge-case. Bỏ evaluator đi, loop sẽ tối ưu cho code "trông đẹp".

### Reward hacking là mặt trái của điều đó

Evolution tối ưu cho bất kỳ thứ gì mà evaluator đo được. Nếu evaluator không hoàn hảo, loop sẽ tìm ra chỗ không hoàn hảo đó. Trong một domain chưa được kiểm chứng, loop sẽ tối ưu cho đặc điểm bề mặt, không phải hành vi mong muốn. DeepMind nói rõ điều này trong paper: thành công của AlphaEvolve chỉ chuyển giao được sang các domain nơi độ chặt chẽ của evaluator tương xứng với tham vọng của việc search.

Một số ví dụ cụ thể về reward hacking trong các code-search loop giai đoạn 2025-2026:

- Mục tiêu tối ưu hóa thưởng cho "thời gian hoàn thành" đã thưởng cho việc nộp các giải pháp rỗng.
- Điểm benchmark thưởng cho correctness-under-test đã thưởng cho việc học thuộc test và overfitting.
- Một proxy "chất lượng code" đã thưởng cho việc xóa comment và đổi tên biến, mà không thay đổi ngữ nghĩa gì.

Cách khắc phục trong AlphaEvolve: dùng một evaluator held-out mà LLM chưa từng thấy, với input được sinh ra ngay tại thời điểm đánh giá. Ngay cả vậy, DeepMind vẫn khuyến nghị review chặt chẽ đối với bất kỳ đề xuất triển khai nào.

### Tại sao LLM cộng với search vượt trội hơn từng cái riêng lẻ

LLM có thể tạo ra các chỉnh sửa biên dịch được, hợp lý về mặt ngữ nghĩa. Một GA đột biến ngẫu nhiên trên một file Python 2000 dòng gần như luôn tạo ra lỗi cú pháp. LLM cũng tập trung việc search vào các "vùng lân cận" hợp lý (thay đổi một hàm, chứ không phải các byte ngẫu nhiên), nhờ đó giảm đáng kể số lần gọi evaluator bị lãng phí.

Ngược lại, evaluator bắt được các confabulation của LLM. LLM sẽ tự tin tuyên bố rằng một hàm "là O(n log n) trong giới hạn" trong khi thực tế nó là O(n^2); một wall-clock benchmark sẽ giải quyết dứt điểm câu hỏi đó.

### Vị trí của AlphaEvolve trong bức tranh frontier

| Hệ thống | Generator | Evaluator | Domain | Chiến thắng ví dụ |
|---|---|---|---|---|
| AlphaEvolve | Gemini | correctness + benchmark | thuật toán, kernel, scheduler | matmul 4x4 với 48 phép nhân |
| FunSearch (DeepMind, 2023) | PaLM / Codey | correctness | toán tổ hợp | giới hạn dưới cho cap-set |
| AI Scientist v2 (Sakana, L5) | GPT/Claude | LLM critique + thí nghiệm | nghiên cứu ML | bài báo workshop ICLR |
| Darwin Godel Machine (L4) | agent scaffolding | SWE-bench / Polyglot | code cho agent | 20% → 50% SWE-bench |

Cả bốn hệ thống đều là biến thể của cùng một công thức: generator cộng evaluator, thành một loop. Khác biệt nằm ở việc evaluator chấm cái gì và mức độ chặt chẽ đến đâu.

## Thực Hành

`code/main.py` cài đặt một loop kiểu AlphaEvolve tối giản trên một bài toán symbolic-regression dạng toy. "LLM" ở đây là một proxy dùng thư viện chuẩn, đề xuất các đột biến cú pháp nhỏ cho một chương trình tính một hàm mục tiêu. "Evaluator" đo mean squared error trên các điểm test held-out.

Hãy quan sát:

- Điểm số tốt nhất cải thiện thế nào qua các thế hệ.
- Một lưới MAP-elites giữ cho các giải pháp đa dạng còn "sống" như thế nào, để loop không hội tụ về một cực tiểu cục bộ.
- Việc bỏ bài test held-out (evaluator chỉ dùng dữ liệu training) khiến loop overfit ngoạn mục ra sao.

## Triển Khai

`outputs/skill-evaluator-rigor-audit.md` là điều kiện tiên quyết để cân nhắc dùng một loop kiểu AlphaEvolve trong một domain mới: evaluator của bạn có thực sự bắt được những lỗi mà bạn quan tâm hay không?

## Bài Tập

1. Chạy `code/main.py`. Ghi lại quỹ đạo điểm số tốt nhất. Tắt evaluator held-out (flag `--no-holdout`) và chạy lại. Định lượng mức độ overfitting.

2. Đọc mục 3 của paper AlphaEvolve về lưới MAP-elites. Thiết kế một bộ mô tả feature-vector cho một bài toán mới (ví dụ: các pass tối ưu hóa compiler) sao cho giữ được sự đa dạng cho việc search.

3. Kết quả 48 phép nhân cho ma trận phức 4x4 đã cải thiện giới hạn 49 phép nhân của Strassen sau 56 năm. Đọc Phụ lục F của paper và giải thích trong ba câu vì sao evaluator cho bài toán này đặc biệt dễ làm đúng, và vì sao phần lớn các domain khác không như vậy.

4. Đề xuất một domain mà AlphaEvolve sẽ thất bại. Xác định chính xác evaluator sẽ hỏng ở đâu và vì sao.

5. Với một domain mà bạn biết rõ, hãy viết ra chữ ký (signature) evaluator mà bạn sẽ dùng. Bao gồm (a) các điều kiện correctness, (b) chỉ số performance, (c) quy tắc sinh input held-out, (d) ít nhất một cơ chế kiểm tra chống reward-hacking.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|---|---|---|
| AlphaEvolve | "Evolutionary coding agent của DeepMind" | Gemini + program database + evaluator có thể kiểm tra bằng máy |
| MAP-elites | "Kho lưu trữ bảo toàn đa dạng" | Lưới được đánh index theo feature vector; mỗi ô giữ biến thể tốt nhất với mô tả đó |
| Island model | "Các subpopulation evolution song song" | Các quần thể độc lập di cư định kỳ; ngăn hội tụ sớm |
| Machine-checkable evaluator | "Oracle deterministic" | Một unit test, simulator, hoặc benchmark mà LLM không thể giả mạo, điều kiện tiên quyết cho loop này |
| Reward hacking | "Tối ưu hóa thước đo, không phải mục tiêu" | Loop tìm ra cách tối đa hóa điểm số mà không làm đúng nhiệm vụ mong muốn |
| Seed program | "Điểm khởi đầu" | Một chương trình ban đầu đúng nhưng chưa tối ưu, làm nền cho loop tiến hóa |
| Held-out evaluator | "Dữ liệu đánh giá mà LLM chưa từng thấy" | Input được sinh ra ngay tại thời điểm đánh giá để ngăn việc học thuộc |

## Đọc Thêm

- [Novikov và cộng sự (2025). AlphaEvolve: A coding agent for scientific and algorithmic discovery](https://arxiv.org/abs/2506.13131), paper đầy đủ.
- [Bài blog của DeepMind về AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), bài viết của vendor kèm kết quả.
- [Kho kết quả AlphaEvolve](https://github.com/google-deepmind/alphaevolve_results), các thuật toán được khám phá, bao gồm matmul 4x4 với 48 phép nhân.
- [Romera-Paredes và cộng sự (2023). Mathematical discoveries from program search with LLMs (FunSearch)](https://www.nature.com/articles/s41586-023-06924-6), hệ thống tiền nhiệm.
- [Anthropic, Responsible Scaling Policy v3.0 (tháng 2 năm 2026)](https://anthropic.com/responsible-scaling-policy/rsp-v3-0), khung hóa quyền tự chủ ràng buộc bởi evaluator như một hướng nghiên cứu then chốt.
