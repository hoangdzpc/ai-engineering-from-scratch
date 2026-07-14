# Statistics for Machine Learning

> Statistics là thứ cho bạn biết model của bạn thực sự hoạt động tốt, hay chỉ đang gặp may.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 06 (Probability and Distributions), 07 (Bayes' Theorem)
**Time:** ~120 phút

## Learning Objectives

- Tính các descriptive statistics, hệ số tương quan Pearson/Spearman, và covariance matrix từ đầu
- Thực hiện hypothesis test (t-test, chi-squared) và diễn giải p-value cùng confidence interval một cách chính xác
- Dùng bootstrap resampling để dựng confidence interval cho bất kỳ metric nào mà không cần giả định về phân phối
- Phân biệt statistical significance với practical significance bằng các thước đo effect size

## The Problem

Bạn huấn luyện hai model. Model A đạt 0.87 trên test set. Model B đạt 0.89. Bạn deploy Model B. Ba tuần sau, các chỉ số production tệ hơn trước. Chuyện gì đã xảy ra?

Thực ra Model B không hề vượt trội hơn Model A. Chênh lệch 0.02 đó chỉ là noise. Test set của bạn quá nhỏ, hoặc variance quá cao, hoặc cả hai. Bạn đã ship một kết quả ngẫu nhiên nhưng lại tưởng là cải thiện.

Chuyện này xảy ra liên tục. Các cú xáo trộn thứ hạng trên Kaggle leaderboard. Các paper không thể reproduce. Các A/B test tuyên bố người thắng chỉ dựa trên vài trăm mẫu. Nguyên nhân gốc rễ luôn giống nhau: ai đó đã bỏ qua statistics.

Statistics cho bạn công cụ để phân biệt signal với noise. Nó cho bạn biết khi nào một chênh lệch là thật, bạn nên tự tin đến mức nào, và cần bao nhiêu dữ liệu trước khi có thể tin vào một kết quả. Mọi ML pipeline, mọi phép so sánh model, mọi thí nghiệm đều cần statistics. Thiếu nó, bạn chỉ đang đoán mò.

## The Concept

### Descriptive Statistics: Tóm tắt dữ liệu của bạn

Trước khi model bất cứ thứ gì, bạn cần biết dữ liệu của mình trông như thế nào. Descriptive statistics nén một dataset thành vài con số nắm bắt được hình dạng của nó.

**Measures of central tendency** (thước đo xu hướng trung tâm) trả lời câu hỏi "điểm giữa nằm ở đâu?"

```
Mean:   sum of all values / count
        mu = (1/n) * sum(x_i)

Median: middle value when sorted
        Robust to outliers. If you have [1, 2, 3, 4, 1000], the mean is 202
        but the median is 3.

Mode:   most frequent value
        Useful for categorical data. For continuous data, rarely informative.
```

Mean là điểm cân bằng. Median là mốc giữa. Khi hai giá trị này lệch nhau, phân phối của bạn bị skew (lệch). Phân phối thu nhập thường có mean >> median (right skew do các tỷ phú kéo lệch). Phân phối loss trong lúc training thường có mean << median (left skew do các mẫu dễ).

**Measures of spread** (thước đo độ phân tán) trả lời câu hỏi "dữ liệu phân tán đến mức nào?"

```
Variance:   average squared deviation from the mean
            sigma^2 = (1/n) * sum((x_i - mu)^2)

Standard deviation:  square root of variance
                     sigma = sqrt(sigma^2)
                     Same units as the data, so more interpretable.

Range:      max - min
            Sensitive to outliers. Almost never useful alone.

IQR:        Q3 - Q1 (interquartile range)
            The range of the middle 50% of the data.
            Robust to outliers. Used for box plots and outlier detection.
```

**Percentile** chia dữ liệu đã sắp xếp thành 100 phần bằng nhau. Percentile thứ 25 (Q1) nghĩa là 25% giá trị nằm dưới mốc này. Percentile thứ 50 chính là median. Percentile thứ 75 là Q3.

```
For latency monitoring:
  P50 = median latency        (typical user experience)
  P95 = 95th percentile       (bad but not worst case)
  P99 = 99th percentile       (tail latency, often 10x the median)
```

Trong ML, bạn quan tâm đến percentile khi xét inference latency, phân phối độ tin cậy của prediction, và hiểu phân phối của error. Một model có average error thấp nhưng P99 error tệ có thể vô dụng với các ứng dụng safety-critical.

**Sample vs population statistics.** Khi tính variance từ một sample, hãy chia cho (n-1) thay vì n. Đây gọi là Bessel's correction. Nó bù đắp cho việc sample mean của bạn không phải là true population mean. Nếu dùng n ở mẫu số, bạn sẽ hệ thống hóa việc ước lượng thấp variance thực. Với (n-1), ước lượng sẽ không bị lệch (unbiased).

```
Population variance: sigma^2 = (1/N) * sum((x_i - mu)^2)
Sample variance:     s^2     = (1/(n-1)) * sum((x_i - x_bar)^2)
```

Trong thực tế: nếu n lớn (hàng nghìn mẫu), sự khác biệt này không đáng kể. Nếu n nhỏ (vài chục mẫu), nó lại quan trọng.

### Correlation: Các biến di chuyển cùng nhau như thế nào

Correlation đo độ mạnh và chiều của một mối quan hệ tuyến tính giữa hai biến.

**Pearson correlation coefficient** đo mức độ liên hệ tuyến tính:

```
r = sum((x_i - x_bar)(y_i - y_bar)) / (n * s_x * s_y)

r = +1:  perfect positive linear relationship
r = -1:  perfect negative linear relationship
r =  0:  no linear relationship (but there might be a nonlinear one!)

Range: [-1, 1]
```

Pearson giả định mối quan hệ là tuyến tính và cả hai biến xấp xỉ phân phối normal. Nó nhạy với outlier. Chỉ một điểm cực trị cũng có thể kéo r từ 0.1 lên 0.9.

**Spearman rank correlation** đo mức độ liên hệ đơn điệu (monotonic):

```
1. Replace each value with its rank (1, 2, 3, ...)
2. Compute Pearson correlation on the ranks

Spearman catches any monotonic relationship, not just linear.
If y = x^3, Pearson gives r < 1 but Spearman gives rho = 1.
```

**Khi nào dùng cái nào:**

```
Pearson:    Both variables are continuous and roughly normal.
            You care about the linear relationship specifically.
            No extreme outliers.

Spearman:   Ordinal data (rankings, ratings).
            Data is not normally distributed.
            You suspect a monotonic but not linear relationship.
            Outliers are present.
```

**Quy tắc vàng:** correlation không hàm ý causation (quan hệ nhân quả). Doanh số kem và số ca đuối nước có correlation vì cả hai đều tăng vào mùa hè. Accuracy của model bạn và số lượng parameter có correlation, nhưng thêm parameter không tự động cải thiện accuracy (xem: overfitting).

### Covariance Matrix

Covariance giữa hai biến đo mức độ chúng biến thiên cùng nhau:

```
Cov(X, Y) = (1/n) * sum((x_i - x_bar)(y_i - y_bar))

Cov(X, Y) > 0:  X and Y tend to increase together
Cov(X, Y) < 0:  when X increases, Y tends to decrease
Cov(X, Y) = 0:  no linear co-movement
```

Với d feature, covariance matrix C là một ma trận d x d trong đó C[i][j] = Cov(feature_i, feature_j). Các phần tử trên đường chéo C[i][i] chính là variance của từng feature.

```
C = | Var(x1)      Cov(x1,x2)  Cov(x1,x3) |
    | Cov(x2,x1)  Var(x2)      Cov(x2,x3) |
    | Cov(x3,x1)  Cov(x3,x2)  Var(x3)     |

Properties:
  - Symmetric: C[i][j] = C[j][i]
  - Positive semi-definite: all eigenvalues >= 0
  - Diagonal = variances
  - Off-diagonal = covariances
```

**Liên hệ với PCA.** PCA phân tích eigendecomposition của covariance matrix. Các eigenvector chính là principal component (các hướng có variance lớn nhất). Các eigenvalue cho bạn biết mỗi component nắm giữ bao nhiêu variance. Đây chính là điều Lesson 10 đã đề cập, nhưng giờ bạn thấy rõ tại sao covariance matrix lại là đối tượng đúng đắn để phân tích: nó mã hóa toàn bộ các mối quan hệ tuyến tính theo cặp trong dữ liệu của bạn.

**Liên hệ với correlation.** Correlation matrix chính là covariance matrix của các biến đã được standardize (mỗi biến chia cho standard deviation của nó). Correlation chuẩn hóa covariance để mọi giá trị nằm trong [-1, 1].

### Hypothesis Testing

Hypothesis testing là một khung để ra quyết định trong điều kiện bất định. Bạn bắt đầu với một claim (giả thuyết), thu thập dữ liệu, rồi xác định xem dữ liệu có nhất quán với claim đó không.

**Cách thiết lập:**

```
Null hypothesis (H0):        the default assumption, usually "no effect"
Alternative hypothesis (H1): what you are trying to show

Example:
  H0: Model A and Model B have the same accuracy
  H1: Model B has higher accuracy than Model A
```

**P-value** là xác suất quan sát được dữ liệu cực đoan như những gì bạn đã thấy, với giả định H0 là đúng. Nó KHÔNG phải là xác suất H0 đúng. Đây là hiểu lầm phổ biến nhất trong statistics.

```
p-value = P(data this extreme | H0 is true)

If p-value < alpha (typically 0.05):
    Reject H0. The result is "statistically significant."
If p-value >= alpha:
    Fail to reject H0. You do not have enough evidence.
    This does NOT mean H0 is true.
```

**Confidence interval** đưa ra một khoảng giá trị hợp lý cho một tham số:

```
95% confidence interval for the mean:
    x_bar +/- z * (s / sqrt(n))

where z = 1.96 for 95% confidence

Interpretation: if you repeated this experiment many times, 95% of the
computed intervals would contain the true mean. It does NOT mean there
is a 95% probability the true mean is in this specific interval.
```

Độ rộng của confidence interval cho bạn biết về độ chính xác (precision). Interval rộng nghĩa là uncertainty cao. Interval hẹp nghĩa là ước lượng của bạn chính xác (precise), nhưng không nhất thiết đúng (accurate) nếu dữ liệu của bạn bị bias.

### The t-test

T-test dùng để so sánh mean. Có nhiều biến thể.

**One-sample t-test:** population mean có khác so với một giá trị giả định hay không?

```
t = (x_bar - mu_0) / (s / sqrt(n))

degrees of freedom = n - 1
```

**Two-sample t-test (independent):** mean của hai nhóm có khác nhau không?

```
t = (x_bar_1 - x_bar_2) / sqrt(s1^2/n1 + s2^2/n2)

This is Welch's t-test, which does not assume equal variances.
Always use Welch's unless you have a specific reason for equal variances.
```

**Paired t-test:** dùng khi các phép đo đến theo cặp (cùng một model được đánh giá trên cùng data split):

```
Compute d_i = x_i - y_i for each pair
Then run a one-sample t-test on the d_i values against mu_0 = 0
```

Trong ML, paired t-test rất phổ biến: bạn chạy cả hai model trên cùng 10 cross-validation fold rồi so sánh điểm số theo từng cặp.

### Chi-squared Test

Chi-squared test kiểm tra xem tần suất quan sát được (observed frequencies) có khớp với tần suất kỳ vọng (expected frequencies) không. Hữu ích với dữ liệu categorical.

```
chi^2 = sum((observed - expected)^2 / expected)

Example: does a language model's output distribution match the
training distribution across categories?

Category    Observed   Expected
Positive       120        100
Negative        80        100
chi^2 = (120-100)^2/100 + (80-100)^2/100 = 4 + 4 = 8

With 1 degree of freedom, chi^2 = 8 gives p < 0.005.
The difference is significant.
```

### A/B Testing cho ML Models

A/B testing trong ML không giống với A/B testing trên web. So sánh model có những thách thức riêng:

```
1. Same test set:    Both models must be evaluated on identical data.
                     Different test sets make comparison meaningless.

2. Multiple metrics: Accuracy alone is not enough. You need precision,
                     recall, F1, latency, and fairness metrics.

3. Variance:         Use cross-validation or bootstrap to estimate
                     the variance of each metric, not just point estimates.

4. Data leakage:     If the test set was used during model selection,
                     your comparison is biased. Hold out a final test set.
```

**Quy trình:**

```
1. Define your metric and significance level (alpha = 0.05)
2. Run both models on the same k-fold cross-validation splits
3. Collect paired scores: [(a1, b1), (a2, b2), ..., (ak, bk)]
4. Compute differences: d_i = b_i - a_i
5. Run a paired t-test on the differences
6. Check: is the mean difference significantly different from 0?
7. Compute a confidence interval for the mean difference
8. Compute effect size (Cohen's d) to judge practical significance
```

### Statistical Significance vs Practical Significance

Một kết quả có thể statistically significant nhưng lại vô nghĩa về mặt thực tiễn. Với đủ nhiều dữ liệu, ngay cả một chênh lệch nhỏ nhặt cũng trở nên statistically significant.

```
Example:
  Model A accuracy: 0.9234
  Model B accuracy: 0.9237
  n = 1,000,000 test samples
  p-value = 0.001

Statistically significant? Yes.
Practically significant? A 0.03% improvement is not worth the
engineering cost of deploying a new model.
```

**Effect size** định lượng mức độ lớn của chênh lệch, độc lập với kích thước mẫu:

```
Cohen's d = (mean_1 - mean_2) / pooled_std

d = 0.2:  small effect
d = 0.5:  medium effect
d = 0.8:  large effect
```

Luôn báo cáo cả p-value lẫn effect size. P-value cho bạn biết chênh lệch có thật hay không. Effect size cho bạn biết nó có quan trọng hay không.

### Multiple Comparison Problem

Khi bạn kiểm tra nhiều hypothesis, một số sẽ "significant" chỉ do ngẫu nhiên. Nếu bạn test 20 điều với alpha = 0.05, bạn sẽ kỳ vọng có 1 false positive ngay cả khi không có gì là thật.

```
P(at least one false positive) = 1 - (1 - alpha)^m

m = 20 tests, alpha = 0.05:
P(false positive) = 1 - 0.95^20 = 0.64

You have a 64% chance of at least one false positive.
```

**Bonferroni correction:** chia alpha cho số lượng test.

```
Adjusted alpha = alpha / m = 0.05 / 20 = 0.0025

Only reject H0 if p-value < 0.0025.
Conservative but simple. Works when tests are independent.
```

Trong ML, điều này quan trọng khi bạn so sánh một model trên nhiều metric, test nhiều cấu hình hyperparameter, hoặc đánh giá trên nhiều dataset.

### Bootstrap Methods

Bootstrapping ước lượng sampling distribution của một statistic bằng cách resample dữ liệu của bạn with replacement (có hoàn lại). Không cần giả định gì về phân phối bên dưới.

**Thuật toán:**

```
1. You have n data points
2. Draw n samples WITH replacement (some points appear multiple times,
   some not at all)
3. Compute your statistic on this bootstrap sample
4. Repeat B times (typically B = 1000 to 10000)
5. The distribution of bootstrap statistics approximates the
   sampling distribution
```

**Bootstrap confidence interval (percentile method):**

```
Sort the B bootstrap statistics
95% CI = [2.5th percentile, 97.5th percentile]
```

**Tại sao bootstrap quan trọng với ML:**

```
- Test set accuracy is a point estimate. Bootstrap gives you
  confidence intervals.
- You cannot assume metric distributions are normal (especially
  for AUC, F1, precision at k).
- Bootstrap works for ANY statistic: median, ratio of two means,
  difference in AUC between two models.
- No closed-form formula needed.
```

**Bootstrap để so sánh model:**

```
1. You have predictions from Model A and Model B on the same test set
2. For each bootstrap iteration:
   a. Resample test indices with replacement
   b. Compute metric_A and metric_B on the resampled set
   c. Store diff = metric_B - metric_A
3. 95% CI for the difference:
   [2.5th percentile of diffs, 97.5th percentile of diffs]
4. If the CI does not contain 0, the difference is significant
```

Cách này robust hơn paired t-test vì không cần bất kỳ giả định nào về phân phối.

### Parametric vs Non-parametric Tests

**Parametric test** giả định một phân phối cụ thể (thường là normal):

```
t-test:         assumes normally distributed data (or large n by CLT)
ANOVA:          assumes normality and equal variances
Pearson r:      assumes bivariate normality
```

**Non-parametric test** không đưa ra giả định nào về phân phối:

```
Mann-Whitney U:     compares two groups (replaces independent t-test)
Wilcoxon signed-rank: compares paired data (replaces paired t-test)
Spearman rho:       correlation on ranks (replaces Pearson)
Kruskal-Wallis:     compares multiple groups (replaces ANOVA)
```

**Khi nào dùng non-parametric:**

```
- Small sample size (n < 30) and data is clearly non-normal
- Ordinal data (ratings, rankings)
- Heavy outliers you cannot remove
- Skewed distributions
```

**Khi nào dùng parametric:**

```
- Large sample size (CLT makes the test statistic approximately normal)
- Data is roughly symmetric without extreme outliers
- More statistical power (better at detecting real differences)
```

Trong các thí nghiệm ML, bạn thường có n nhỏ (5 hoặc 10 cross-validation fold), nên non-parametric test như Wilcoxon signed-rank thường phù hợp hơn t-test.

### Central Limit Theorem: Ý nghĩa thực tiễn

CLT nói rằng phân phối của các sample mean tiến gần đến một phân phối normal khi n tăng lên, bất kể phân phối của population bên dưới là gì.

```
If X_1, X_2, ..., X_n are iid with mean mu and variance sigma^2:

    X_bar ~ Normal(mu, sigma^2 / n)    as n -> infinity

Works for n >= 30 in most cases.
For highly skewed distributions, you might need n >= 100.
```

**Tại sao điều này quan trọng với ML:**

```
1. Justifies confidence intervals and t-tests on aggregated metrics
2. Explains why averaging over cross-validation folds gives stable
   estimates even when individual folds vary wildly
3. Mini-batch gradient descent works because the average gradient
   over a batch approximates the true gradient (CLT in action)
4. Ensemble methods: averaging predictions from many models gives
   more stable output than any single model
```

**CLT KHÔNG làm được gì:**

```
- Does NOT make your data normal. It makes the MEAN of samples normal.
- Does NOT work for heavy-tailed distributions with infinite variance
  (Cauchy distribution).
- Does NOT apply to dependent data (time series without correction).
```

### Các sai lầm thống kê thường gặp trong ML Papers

1. **Test trên training set.** Đảm bảo bị overfitting. Luôn giữ lại một phần dữ liệu mà model chưa từng thấy trong lúc training.

2. **Không có confidence interval.** Báo cáo một con số accuracy duy nhất mà không có uncertainty khiến kết quả không thể reproduce hay xác minh được.

3. **Bỏ qua multiple comparison.** Test 50 cấu hình rồi chỉ báo cáo cái tốt nhất mà không điều chỉnh sẽ làm tăng tỷ lệ false positive.

4. **Nhầm lẫn giữa statistical và practical significance.** Một p-value 0.001 trên một cải thiện accuracy 0.01% là không có ý nghĩa thực tiễn.

5. **Dùng accuracy trên dữ liệu imbalanced.** 99% accuracy trên một dataset có 99% negative class nghĩa là model chẳng học được gì. Hãy dùng precision, recall, F1, hoặc AUC.

6. **Cherry-picking metric.** Chỉ báo cáo metric mà model của bạn thắng. Đánh giá trung thực phải báo cáo mọi metric liên quan.

7. **Rò rỉ thông tin giữa train/test split.** Normalize trước khi split, hoặc dùng dữ liệu tương lai để predict quá khứ.

8. **Test set nhỏ mà không có ước lượng variance.** Đánh giá trên 100 mẫu rồi tuyên bố cải thiện 2% chỉ là noise, không phải signal.

9. **Giả định độc lập khi dữ liệu không độc lập.** Ảnh y tế từ cùng một bệnh nhân, nhiều câu từ cùng một tài liệu. Các quan sát trong cùng một nhóm có tương quan với nhau.

10. **P-hacking.** Thử nhiều test, subset, hoặc tiêu chí loại trừ khác nhau cho đến khi được p < 0.05. Kết quả khi đó chỉ là sản phẩm của quá trình tìm kiếm, không phải sự thật.

## Building It

Bạn sẽ triển khai:

1. **Descriptive statistics từ đầu** (mean, median, mode, standard deviation, percentile, IQR)
2. **Các hàm correlation** (Pearson và Spearman, cùng covariance matrix)
3. **Hypothesis test** (one-sample t-test, two-sample t-test, chi-squared test)
4. **Bootstrap confidence interval** (cho bất kỳ statistic nào, không cần giả định)
5. **A/B test simulator** (sinh dữ liệu, test, kiểm tra Type I và Type II error)
6. **Demo statistical vs practical significance** (cho thấy n lớn khiến mọi thứ đều trở nên "significant")

Tất cả đều làm từ đầu, chỉ dùng `math` và `random`. Không dùng numpy, không dùng scipy.

## Key Terms

| Term | Definition |
|---|---|
| Mean | Tổng các giá trị chia cho số lượng. Nhạy với outlier. |
| Median | Giá trị nằm giữa của dữ liệu đã sắp xếp. Robust với outlier. |
| Standard deviation | Căn bậc hai của variance. Đo độ phân tán theo đơn vị gốc. |
| Percentile | Giá trị mà một tỷ lệ phần trăm dữ liệu cho trước nằm dưới nó. |
| IQR | Interquartile range. Q3 trừ Q1. Độ phân tán của 50% dữ liệu ở giữa. |
| Pearson correlation | Đo mức độ liên hệ tuyến tính giữa hai biến. Nằm trong [-1, 1]. |
| Spearman correlation | Đo mức độ liên hệ đơn điệu (monotonic) dựa trên rank. |
| Covariance matrix | Ma trận chứa covariance theo từng cặp giữa tất cả các feature. |
| Null hypothesis | Giả định mặc định rằng không có hiệu ứng hoặc không có khác biệt. |
| p-value | Xác suất quan sát dữ liệu cực đoan như vậy với giả định null hypothesis đúng. |
| Confidence interval | Khoảng giá trị hợp lý cho một tham số ở một mức độ tin cậy cho trước. |
| t-test | Kiểm tra xem các mean có khác nhau đáng kể hay không. Dùng phân phối t. |
| Chi-squared test | Kiểm tra xem tần suất quan sát có khác tần suất kỳ vọng hay không. |
| Effect size | Độ lớn của một chênh lệch, độc lập với kích thước mẫu. Cohen's d là phổ biến nhất. |
| Bonferroni correction | Chia ngưỡng significance cho số lượng test để kiểm soát false positive. |
| Bootstrap | Resampling with replacement để ước lượng sampling distribution. |
| Type I error | False positive. Reject H0 trong khi nó đúng. |
| Type II error | False negative. Không reject H0 trong khi nó sai. |
| Statistical power | Xác suất reject đúng một H0 sai. Power = 1 trừ tỷ lệ Type II error. |
| Central limit theorem | Sample mean hội tụ về phân phối normal khi kích thước mẫu tăng. |
| Parametric test | Giả định một phân phối cụ thể cho dữ liệu (thường là normal). |
| Non-parametric test | Không đưa ra giả định nào về phân phối. Hoạt động trên rank hoặc dấu. |
</content>
