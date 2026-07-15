# Fairness Criteria - Group, Individual, Counterfactual

> Ba nhóm chính cấu trúc nên toàn bộ tài liệu về fairness. Group fairness: demographic parity, equalized odds, conditional use accuracy equality, tức là các tỷ lệ trung bình bằng nhau giữa các nhóm được bảo vệ (protected groups). Individual fairness (Dwork et al. 2012): các cá nhân tương tự nhau phải nhận được quyết định tương tự nhau, dựa trên Lipschitz condition áp lên decision map. Counterfactual fairness (Kusner et al. 2017): một quyết định được xem là công bằng với một cá nhân nếu nó không đổi khi các sensitive attributes của cá nhân đó bị thay đổi một cách counterfactual (giả định phản thực). Kết quả lý thuyết năm 2024 (NeurIPS 2024): tồn tại một đánh đổi nội tại giữa CF (counterfactual fairness) và độ chính xác; có một phương pháp model-agnostic để chuyển một predictor tối ưu nhưng không công bằng thành một predictor thỏa CF với mức tổn thất độ chính xác có giới hạn. Backtracking counterfactuals (arXiv:2401.13935, tháng 1/2024): một paradigm mới giúp tránh việc phải can thiệp (intervention) lên các thuộc tính được luật pháp bảo vệ. Sự dung hòa về mặt triết học (ICLR Blogposts 2024): với causal graph phù hợp, việc thỏa mãn một số tiêu chí group fairness nhất định sẽ kéo theo counterfactual fairness.

**Loại:** Learn
**Ngôn ngữ:** Python (thư viện chuẩn, so sánh ba tiêu chí)
**Kiến thức nền:** Phase 18 · 20 (bias), Phase 02 (classical ML)
**Thời lượng:** ~60 phút

## Mục tiêu học tập

- Phát biểu được ba tiêu chí group-fairness (demographic parity, equalized odds, conditional use accuracy equality) và một kết quả bất khả thi (impossibility result).
- Mô tả được individual fairness theo công thức Lipschitz của Dwork et al. 2012.
- Mô tả được counterfactual fairness và sự phụ thuộc của nó vào causal graph.
- Giải thích được backtracking counterfactuals và lý do chúng tránh được vấn đề can thiệp lên protected attribute.

## Vấn đề

Bài 20 nói về việc đo lường bias. Bài 21 nói về việc định nghĩa chuẩn mực fairness mà việc đo lường đó cần phục vụ. Ba nhóm tiêu chí đưa ra các chuẩn mực khác nhau về mặt cấu trúc, một mô hình có thể vừa group-fair vừa individual-unfair, hoặc counterfactually fair nhưng lại group-unfair. Việc chọn một chuẩn mực là một quyết định mang tính chính sách (policy decision); không có chuẩn mực nào tối ưu một cách phổ quát.

## Khái niệm

### Group fairness

- **Demographic parity.** P(Y=1 | A=a) = P(Y=1 | A=a') với mọi nhóm. Tức là tỷ lệ chấp nhận (acceptance rate) bằng nhau.
- **Equalized odds.** P(Y=1 | Y*=y, A=a) = P(Y=1 | Y*=y, A=a'). Tức là TPR và FPR bằng nhau giữa các nhóm.
- **Conditional use accuracy equality.** P(Y*=y | Y=y, A=a) = P(Y*=y | Y=y, A=a'). Tức là predictive value bằng nhau giữa các nhóm.

Impossibility (Chouldechova, Kleinberg-Mullainathan-Raghavan 2017): ba tiêu chí này không thể đồng thời được thỏa mãn khi base rate giữa các nhóm không bằng nhau.

### Individual fairness

Dwork et al. 2012. Một decision map f được gọi là individually fair đối với một similarity metric d dành riêng cho task nếu |f(x) - f(x')| <= L * d(x, x') với hằng số Lipschitz L nào đó. Các cá nhân tương tự nhau sẽ nhận quyết định tương tự nhau.

Yêu cầu phải định nghĩa được d. Đây là câu hỏi mang tính chính sách, không phải câu hỏi thống kê.

### Counterfactual fairness

Kusner et al. 2017. Một quyết định được xem là counterfactually fair với cá nhân i nếu, dưới một causal model của tổng thể (population), quyết định đó không đổi khi các sensitive attributes của i bị thay đổi theo hướng counterfactual.

Yêu cầu phải có một causal DAG. DAG này là một lựa chọn mô hình hóa (modeling choice). Counterfactual fairness chỉ đáng tin cậy tương ứng với mức độ hợp lý của DAG đó.

### Đánh đổi giữa CF và độ chính xác

Kết quả lý thuyết NeurIPS 2024: tồn tại một đánh đổi nội tại giữa counterfactual fairness và độ chính xác dự đoán. Có một phương pháp model-agnostic có thể chuyển một predictor tối ưu nhưng không công bằng thành một predictor thỏa CF, với một mức tổn thất độ chính xác có giới hạn. Mức tổn thất độ chính xác này phụ thuộc vào độ lớn của hệ số ứng với sensitive attribute trong predictor tối ưu (nhưng không công bằng) ban đầu.

### Backtracking counterfactuals

arXiv:2401.13935 (tháng 1/2024). Các counterfactual truyền thống yêu cầu can thiệp (intervention) lên sensitive attribute, ví dụ đặt câu hỏi "quyết định có thay đổi không nếu người này thuộc giới tính khác." Về mặt pháp lý, điều này có vấn đề: luật phân loại (classification law) không cho phép can thiệp lên các protected attribute.

Backtracking counterfactuals đảo ngược hướng tiếp cận: thay vì can thiệp lên attribute, ta đặt câu hỏi tổ hợp nào của các đặc trưng thực tế (actual features) của cá nhân đó sẽ tạo ra kết quả counterfactual mong muốn. Cách này tránh được vấn đề pháp lý nói trên.

### Sự dung hòa về mặt triết học

ICLR Blogposts 2024. Khi đã có một causal graph, việc thỏa mãn một số tiêu chí group-fairness nhất định sẽ kéo theo counterfactual fairness. Ba nhóm tiêu chí này không hoàn toàn độc lập với nhau (orthogonal); chúng chỉ là những khía cạnh khác nhau của cùng một cấu trúc causal nền tảng.

Điều này không giải quyết được các impossibility theorem (base rate không bằng nhau vẫn ngăn cản việc đồng thời thỏa mãn group fairness). Nhưng nó cho thấy sự đối lập bề ngoài giữa "group" và "individual / counterfactual" một phần là hệ quả của việc chưa nói rõ ràng về causal model đang dùng.

### Vị trí của bài này trong Phase 18

Bài 20 là đo lường bias. Bài 21 là định nghĩa fairness. Bài 22 là privacy (differential privacy). Bài 23 là watermarking. Đây là các bài liên quan đến allocation (phân bổ), bổ sung cho nhóm bài liên quan đến deception (Bài 7-11).

## Thực hành

`code/main.py` xây dựng một bộ dữ liệu binary-classification giả lập (toy dataset) có một sensitive attribute và base rate không bằng nhau giữa các nhóm. Tính demographic parity, equalized odds, và conditional use accuracy equality trên một classifier đơn giản. Quan sát ba metric này mâu thuẫn với nhau. Áp dụng một cách re-weighting nhắm tới demographic parity và quan sát cái giá phải trả (cost) của nó lên hai metric còn lại.

## Sản phẩm đầu ra

Bài học này tạo ra `outputs/skill-fairness-criterion.md`. Với một tuyên bố (claim) hoặc chính sách về fairness cho trước, xác định tiêu chí nào đang được viện dẫn, mô hình có thể thỏa mãn các tiêu chí còn lại hay không dưới điều kiện base rate không bằng nhau đã nêu, và causal DAG nào mà tuyên bố đó đang ngầm dựa vào.

## Bài tập

1. Chạy `code/main.py`. Báo cáo ba group metric trên dữ liệu mặc định. Áp dụng re-weighting nhắm tới demographic parity rồi báo cáo lại.

2. Cài đặt individual-fairness metric của Dwork et al. 2012 dùng L2 trên các đặc trưng không nhạy cảm (non-sensitive features). Báo cáo có bao nhiêu cặp vi phạm điều kiện Lipschitz với hằng số L=1.

3. Đọc Kusner et al. 2017. Xây dựng một causal DAG hai đặc trưng đơn giản cho bài toán chấm điểm hồ sơ (resume scoring) và xác định điều kiện counterfactual-fairness mà nó ngụ ý.

4. Bài báo 2024 về backtracking counterfactuals tránh việc can thiệp lên protected attribute. Mô tả một tình huống mà điều này có ý nghĩa đối với việc tuân thủ pháp luật (legal compliance).

5. Sự dung hòa ICLR 2024 lập luận rằng group fairness và counterfactual fairness là các khía cạnh của cùng một cấu trúc. Chọn hai trong ba tiêu chí trong `code/main.py` và phát biểu giả định causal (causal assumption) nào sẽ khiến chúng tương đương nhau.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| Demographic parity | "tỷ lệ bằng nhau" | P(Y=1 | A=a) bằng nhau giữa các nhóm |
| Equalized odds | "TPR/FPR bằng nhau" | True-positive rate và false-positive rate bằng nhau giữa các nhóm |
| Conditional use accuracy | "PPV/NPV bằng nhau" | Predictive value bằng nhau giữa các nhóm |
| Individual fairness | "điều kiện Lipschitz" | Các cá nhân tương tự nhau nhận quyết định tương tự nhau |
| Counterfactual fairness | "bất biến trước thay đổi causal" | Quyết định không đổi dưới sự thay đổi counterfactual của attribute |
| Backtracking counterfactual | "giải thích qua dữ liệu thực tế" | Suy luận counterfactual theo hướng ngược từ kết quả, không phải xuôi từ attribute |
| Impossibility theorem | "ba tiêu chí xung đột nhau" | Chouldechova / KMR 2017: các tiêu chí group loại trừ lẫn nhau khi base rate không bằng nhau |

## Đọc thêm

- [Dwork et al. - Fairness through Awareness (arXiv:1104.3913)](https://arxiv.org/abs/1104.3913), individual fairness
- [Kusner, Loftus, Russell, Silva - Counterfactual Fairness (arXiv:1703.06856)](https://arxiv.org/abs/1703.06856), counterfactual fairness
- [Chouldechova - Fair prediction with disparate impact (arXiv:1703.00056)](https://arxiv.org/abs/1703.00056), impossibility
- [Backtracking Counterfactuals (arXiv:2401.13935)](https://arxiv.org/abs/2401.13935), paradigm mới cho việc can thiệp lên protected attribute
