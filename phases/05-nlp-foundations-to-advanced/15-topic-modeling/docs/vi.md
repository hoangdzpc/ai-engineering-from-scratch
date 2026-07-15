# Topic Modeling - LDA và BERTopic

> LDA: documents là hỗn hợp của các topic, topic là phân phối xác suất trên các từ. BERTopic: documents được gom cụm trong không gian embedding, các cụm chính là topic. Cùng mục tiêu, khác cách phân rã.

**Loại:** Học
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 5 · 02 (BoW + TF-IDF), Phase 5 · 03 (Word2Vec)
**Thời gian:** ~45 phút

## Vấn Đề

Bạn có 10.000 ticket hỗ trợ khách hàng, 50.000 bài báo, hoặc 200.000 tweet. Bạn cần biết bộ dữ liệu này nói về điều gì mà không phải đọc hết. Bạn không có sẵn nhãn phân loại. Thậm chí bạn cũng không biết có bao nhiêu category tồn tại.

Topic modeling giải quyết bài toán đó mà không cần supervision. Đưa vào một corpus, nhận lại một tập nhỏ các topic mạch lạc, và với mỗi document, một phân phối xác suất trên các topic đó.

Có hai họ thuật toán chiếm ưu thế. LDA (2003) coi mỗi document là một hỗn hợp của các latent topic, và mỗi topic là một phân phối trên các từ. Suy luận (inference) mang tính Bayesian. LDA vẫn được dùng trong production khi cần gán topic theo kiểu mixed-membership và cần phân phối xác suất từng từ có thể giải thích được.

BERTopic (2020) encode document bằng BERT, giảm chiều bằng UMAP, gom cụm bằng HDBSCAN, và trích xuất từ khóa của topic thông qua class-based TF-IDF. Nó vượt trội với văn bản ngắn, mạng xã hội, và bất kỳ trường hợp nào mà độ tương đồng ngữ nghĩa quan trọng hơn sự trùng lặp từ vựng. Mỗi document chỉ nhận một topic duy nhất, đây là một hạn chế đối với nội dung dài.

Bài học này xây dựng trực giác cho cả hai phương pháp và chỉ ra nên chọn cái nào cho một corpus cụ thể.

## Khái Niệm

![LDA mixture model vs BERTopic clustering](../assets/topic-modeling.svg)

**Câu chuyện sinh (generative story) của LDA.** Mỗi topic là một phân phối trên các từ. Mỗi document là một hỗn hợp của các topic. Để sinh ra một từ trong document, ta lấy mẫu (sample) một topic từ hỗn hợp topic của document đó, rồi lấy mẫu một từ từ phân phối của topic đó. Inference làm ngược lại quá trình này: cho trước các từ quan sát được, suy ra phân phối topic của từng document và phân phối từ của từng topic. Collapsed Gibbs sampling hoặc variational Bayes thực hiện phần tính toán này.

Output chính của LDA:

- `doc_topic`: ma trận `(n_docs, n_topics)`, mỗi hàng có tổng bằng 1 (hỗn hợp topic của document).
- `topic_word`: ma trận `(n_topics, vocab_size)`, mỗi hàng có tổng bằng 1 (phân phối từ của topic).

**Pipeline của BERTopic.**

1. Encode mỗi document bằng một sentence transformer (ví dụ `all-MiniLM-L6-v2`). Vector 384 chiều.
2. Giảm chiều bằng UMAP xuống còn khoảng 5 chiều. Embedding của BERT có số chiều quá cao để gom cụm trực tiếp.
3. Gom cụm bằng HDBSCAN. Dựa trên mật độ (density-based), tạo ra các cụm có kích thước khác nhau và một nhãn "outlier".
4. Với mỗi cụm, tính class-based TF-IDF trên các document trong cụm để trích xuất các từ hàng đầu.

Output là một topic cho mỗi document (cộng thêm nhãn outlier -1). Tùy chọn, có thể lấy soft membership thông qua vector xác suất của HDBSCAN.

## Xây Dựng

### Bước 1: LDA với scikit-learn

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import numpy as np


def fit_lda(documents, n_topics=5, max_features=1000):
    cv = CountVectorizer(
        max_features=max_features,
        stop_words="english",
        min_df=2,
        max_df=0.9,
    )
    X = cv.fit_transform(documents)
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=50,
        learning_method="online",
    )
    doc_topic = lda.fit_transform(X)
    feature_names = cv.get_feature_names_out()
    return lda, cv, doc_topic, feature_names


def print_top_words(lda, feature_names, n_top=10):
    for idx, topic in enumerate(lda.components_):
        top_idx = np.argsort(-topic)[:n_top]
        words = [feature_names[i] for i in top_idx]
        print(f"topic {idx}: {' '.join(words)}")
```

Lưu ý: stopwords bị loại bỏ, `min_df` và `max_df` lọc bớt các từ hiếm và các từ xuất hiện khắp nơi, dùng `CountVectorizer` (không phải `TfidfVectorizer`) vì LDA yêu cầu đầu vào là số đếm thô (raw counts).

### Bước 2: BERTopic (production)

```python
from bertopic import BERTopic

topic_model = BERTopic(
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    min_topic_size=15,
    verbose=True,
)

topics, probs = topic_model.fit_transform(documents)
info = topic_model.get_topic_info()
print(info.head(20))
valid_topics = info[info["Topic"] != -1]["Topic"].tolist()
for topic_id in valid_topics[:5]:
    print(f"topic {topic_id}: {topic_model.get_topic(topic_id)[:10]}")
```

Bộ lọc `Topic != -1` loại bỏ bucket outlier của BERTopic (các document mà HDBSCAN không gom cụm được). `min_topic_size` kiểm soát kích thước cụm tối thiểu của HDBSCAN; giá trị mặc định của thư viện BERTopic là 10. Ví dụ này đặt rõ ràng là 15 phù hợp với quy mô của bài học. Với corpus trên 10.000 document, hãy tăng lên 50 hoặc 100.

### Bước 3: đánh giá

Cả hai phương pháp đều cho ra các từ khóa của topic. Vấn đề là liệu các từ đó có mạch lạc (cohere) với nhau hay không.

- **Topic coherence (c_v).** Kết hợp NPMI (normalized pointwise mutual information) của các cặp từ hàng đầu trên các cửa sổ ngữ cảnh trượt (sliding-window), tổng hợp các điểm số thành các vector topic, rồi so sánh các vector đó bằng cosine similarity. Càng cao càng tốt. Dùng `gensim.models.CoherenceModel` với `coherence="c_v"`.
- **Topic diversity.** Tỷ lệ các từ duy nhất trong số các từ hàng đầu của tất cả các topic. Càng cao càng tốt (các topic không trùng lặp nhau).
- **Kiểm tra định tính.** Đọc các từ hàng đầu của từng topic. Chúng có gọi tên được một thứ thực sự không? Đánh giá của con người vẫn là tuyến phòng thủ cuối cùng.

## Chọn Cái Nào

| Tình huống | Chọn |
|-----------|------|
| Văn bản ngắn (tweets, reviews, headlines) | BERTopic |
| Document dài với hỗn hợp topic | LDA |
| Không có GPU / compute hạn chế | LDA hoặc NMF |
| Cần phân phối đa topic ở cấp độ document | LDA |
| Tích hợp LLM để đặt tên topic | BERTopic (hỗ trợ trực tiếp) |
| Triển khai trên edge với tài nguyên hạn chế | LDA |
| Độ mạch lạc ngữ nghĩa (semantic coherence) tối đa | BERTopic |

Yếu tố thực tế quan trọng nhất là độ dài document. BERT embedding sẽ bị cắt bớt (truncate); còn số đếm của LDA hoạt động với bất kỳ độ dài nào. Với document dài hơn context của embedding model, hãy chia nhỏ (chunk) rồi tổng hợp lại, hoặc dùng LDA.

## Sử Dụng

Bộ công cụ của năm 2026:

- **BERTopic.** Mặc định cho văn bản ngắn và bất cứ trường hợp nào mà ngữ nghĩa quan trọng.
- **`gensim.models.LdaModel`.** LDA cổ điển cho production, trưởng thành, đã được kiểm chứng qua thực tế (battle-tested).
- **`sklearn.decomposition.LatentDirichletAllocation`.** LDA dễ dùng cho thử nghiệm.
- **NMF.** Non-negative matrix factorization. Một lựa chọn thay thế nhanh cho LDA, chất lượng tương đương trên văn bản ngắn.
- **Top2Vec.** Thiết kế tương tự BERTopic. Cộng đồng nhỏ hơn nhưng tốt trên một số benchmark.
- **FASTopic.** Mới hơn, nhanh hơn BERTopic trên các corpus rất lớn.
- **LLM-based labeling.** Chạy bất kỳ phương pháp gom cụm nào, sau đó prompt một model để đặt tên cho từng cụm.

## Triển Khai

Lưu thành `outputs/skill-topic-picker.md`:

```markdown
---
name: topic-picker
description: Pick LDA or BERTopic for a corpus. Specify library, knobs, evaluation.
version: 1.0.0
phase: 5
lesson: 15
tags: [nlp, topic-modeling]
---

Given a corpus description (document count, avg length, domain, language, compute budget), output:

1. Algorithm. LDA / NMF / BERTopic / Top2Vec / FASTopic. One-sentence reason.
2. Configuration. Number of topics: `recommended = max(5, round(sqrt(n_docs)))`, clamped to 200 for corpora under 40,000 docs; permit >200 only when the corpus is genuinely large (>40k) and note the increased compute cost. `min_df` / `max_df` filters and embedding model for neural approaches also belong here.
3. Evaluation. Topic coherence (c_v) via `gensim.models.CoherenceModel`, topic diversity, and a 20-sample human read.
4. Failure mode to probe. For LDA, "junk topics" absorbing stopwords and frequent terms. For BERTopic, the -1 outlier cluster swallowing ambiguous documents.

Refuse BERTopic on documents longer than the embedding model's context window without a chunking strategy. Refuse LDA on very short text (tweets, reviews under 10 tokens) as coherence collapses. Flag any n_topics choice below 5 as likely wrong; flag >200 on corpora under 40k docs as likely over-splitting.
```

## Bài Tập

1. **Dễ.** Fit LDA với 5 topic trên bộ dữ liệu 20 Newsgroups. In ra 10 từ hàng đầu của mỗi topic. Đặt tên cho từng topic bằng tay. Thuật toán có tìm ra đúng các category thực sự không?
2. **Trung bình.** Fit BERTopic trên cùng tập con 20 Newsgroups đó. So sánh số lượng topic tìm được, các từ hàng đầu, và độ mạch lạc định tính so với LDA. Phương pháp nào bộc lộ các category thực sự rõ ràng hơn?
3. **Khó.** Tính c_v coherence cho cả LDA và BERTopic trên corpus của bạn. Chạy mỗi phương pháp với 5, 10, 20, 50 topic. Vẽ biểu đồ coherence theo số lượng topic. Báo cáo phương pháp nào ổn định hơn khi số lượng topic thay đổi.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Topic | Một chủ đề mà corpus nói về | Một phân phối xác suất trên các từ (LDA) hoặc một cụm các document tương tự nhau (BERTopic). |
| Mixed membership | Document thuộc nhiều topic | LDA gán cho mỗi document một phân phối trên tất cả các topic. |
| UMAP | Giảm chiều dữ liệu | Manifold learning giúp bảo toàn cấu trúc cục bộ; được dùng trong BERTopic. |
| HDBSCAN | Gom cụm theo mật độ | Tìm ra các cụm có kích thước khác nhau; tạo nhãn "noise" (-1) cho các outlier. |
| c_v coherence | Chỉ số đo chất lượng topic | Trung bình pointwise mutual information của các từ hàng đầu của topic trong các cửa sổ trượt. |

## Đọc Thêm

- [Blei, Ng, Jordan (2003). Latent Dirichlet Allocation](https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf) - bài báo gốc về LDA.
- [Grootendorst (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure](https://arxiv.org/abs/2203.05794) - bài báo gốc về BERTopic.
- [Röder, Both, Hinneburg (2015). Exploring the Space of Topic Coherence Measures](https://svn.aksw.org/papers/2015/WSDM_Topic_Evaluation/public.pdf) - bài báo giới thiệu c_v và các chỉ số liên quan.
- [BERTopic documentation](https://maartengr.github.io/BERTopic/) - tài liệu tham khảo cho production. Nhiều ví dụ xuất sắc.
