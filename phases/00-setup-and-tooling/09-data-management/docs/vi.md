# Quản Lý Dữ Liệu (Data Management)

> Dữ liệu là nhiên liệu. Cách bạn quản lý nó quyết định tốc độ bạn đi được bao xa.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 0, Lesson 01
**Thời gian:** ~45 phút

## Mục Tiêu Học Tập

- Load, stream, và cache datasets bằng thư viện `datasets` của Hugging Face
- Chuyển đổi qua lại giữa các định dạng CSV, JSON, Parquet, và Arrow, đồng thời giải thích được đánh đổi (tradeoff) giữa chúng
- Tạo các train/validation/test split có thể tái lập được bằng cách cố định random seed
- Quản lý các file model và dataset kích thước lớn bằng `.gitignore`, Git LFS, hoặc DVC

## Vấn Đề

Mọi dự án AI đều bắt đầu từ dữ liệu. Bạn cần tìm dataset, tải chúng về, chuyển đổi giữa các định dạng, chia (split) chúng ra để training và evaluation, rồi version hóa chúng để các thí nghiệm (experiment) có thể tái lập được. Nếu lần nào cũng làm thủ công thì sẽ chậm và dễ sai sót. Bạn cần một workflow có thể lặp lại được.

## Khái Niệm

```mermaid
graph TD
    A["Hugging Face Hub"] --> B["datasets library"]
    B --> C["Load / Stream"]
    C --> D["Local Cache<br/>~/.cache/huggingface/"]
    B --> E["Format Conversion<br/>CSV, JSON, Parquet, Arrow"]
    E --> F["Data Splits<br/>train / val / test"]
    F --> G["Your Training Pipeline"]
```

Thư viện `datasets` của Hugging Face là cách chuẩn để load dữ liệu cho công việc AI. Nó xử lý sẵn việc tải về, cache, chuyển đổi định dạng, và streaming.

## Bắt Tay Vào Làm

### Bước 1: Cài đặt thư viện datasets

```bash
pip install datasets huggingface_hub
```

### Bước 2: Load một dataset

```python
from datasets import load_dataset

dataset = load_dataset("imdb")
print(dataset)
print(dataset["train"][0])
```

Lệnh này tải về dataset đánh giá phim IMDB. Sau lần tải đầu tiên, nó sẽ load từ cache tại `~/.cache/huggingface/datasets/`.

### Bước 3: Stream các dataset lớn

Một số dataset quá lớn để chứa vừa trên ổ đĩa. Streaming sẽ load chúng từng dòng một mà không cần tải toàn bộ về.

```python
dataset = load_dataset("wikimedia/wikipedia", "20220301.en", split="train", streaming=True)

for i, example in enumerate(dataset):
    print(example["title"])
    if i >= 4:
        break
```

Streaming trả về cho bạn một `IterableDataset`. Bạn xử lý từng dòng khi chúng được trả về. Mức sử dụng bộ nhớ giữ nguyên bất kể kích thước dataset lớn cỡ nào.

### Bước 4: Các định dạng dataset

Thư viện `datasets` sử dụng Apache Arrow làm nền tảng bên dưới. Bạn có thể chuyển đổi sang các định dạng khác tùy theo nhu cầu của pipeline.

```python
dataset = load_dataset("imdb", split="train")

dataset.to_csv("imdb_train.csv")
dataset.to_json("imdb_train.json")
dataset.to_parquet("imdb_train.parquet")
```

So sánh các định dạng:

| Định dạng | Kích thước | Tốc độ đọc | Phù hợp nhất cho |
|--------|------|-----------|----------|
| CSV | Lớn | Chậm | Dễ đọc cho con người, spreadsheet |
| JSON | Lớn | Chậm | API, dữ liệu lồng nhau (nested) |
| Parquet | Nhỏ | Nhanh | Analytics, truy vấn dạng cột (columnar) |
| Arrow | Nhỏ | Nhanh nhất | Xử lý trong bộ nhớ (đây là những gì `datasets` dùng nội bộ) |

Đối với công việc AI, Parquet là định dạng lưu trữ tốt nhất. Arrow là thứ bạn làm việc cùng trong bộ nhớ. CSV và JSON dùng để trao đổi (interchange) dữ liệu.

### Bước 5: Chia dữ liệu (Data splits)

Mọi dự án ML đều cần ba phần chia (split):

- **Train**: Model học từ phần này (thường chiếm 80%)
- **Validation**: Bạn kiểm tra tiến độ trong quá trình training (thường chiếm 10%)
- **Test**: Đánh giá cuối cùng sau khi training xong (thường chiếm 10%)

Một số dataset đã được chia sẵn. Khi chưa có, bạn tự chia lấy:

```python
dataset = load_dataset("imdb", split="train")

split = dataset.train_test_split(test_size=0.2, seed=42)
train_val = split["train"].train_test_split(test_size=0.125, seed=42)

train_ds = train_val["train"]
val_ds = train_val["test"]
test_ds = split["test"]

print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
```

Luôn đặt một seed để đảm bảo khả năng tái lập. Cùng một seed sẽ luôn cho ra cùng một cách chia mỗi lần chạy.

### Bước 6: Tải về và cache model

Model thường là các file có kích thước lớn. Thư viện `huggingface_hub` xử lý việc tải về và cache.

```python
from huggingface_hub import hf_hub_download, snapshot_download

model_path = hf_hub_download(
    repo_id="sentence-transformers/all-MiniLM-L6-v2",
    filename="config.json"
)
print(f"Cached at: {model_path}")

model_dir = snapshot_download("sentence-transformers/all-MiniLM-L6-v2")
print(f"Full model at: {model_dir}")
```

Model được cache tại `~/.cache/huggingface/hub/`. Sau khi đã tải về, chúng sẽ load ngay lập tức ở những lần chạy sau.

### Bước 7: Xử lý các file lớn

Model weights và dataset lớn không nên đưa vào git. Có ba lựa chọn:

**Lựa chọn A: .gitignore (đơn giản nhất)**

```
*.bin
*.safetensors
*.pt
*.onnx
data/*.parquet
data/*.csv
models/
```

**Lựa chọn B: Git LFS (theo dõi các file lớn trong git)**

```bash
git lfs install
git lfs track "*.bin"
git lfs track "*.safetensors"
git add .gitattributes
```

Git LFS lưu các pointer trong repo của bạn còn file thật nằm trên một server riêng. GitHub cho miễn phí 1 GB.

**Lựa chọn C: DVC (data version control)**

```bash
pip install dvc
dvc init
dvc add data/training_set.parquet
git add data/training_set.parquet.dvc data/.gitignore
git commit -m "Track training data with DVC"
```

DVC tạo ra các file `.dvc` nhỏ, trỏ đến dữ liệu của bạn. Dữ liệu thực sự nằm trên S3, GCS, hoặc một remote storage backend khác.

| Cách tiếp cận | Độ phức tạp | Phù hợp nhất cho |
|----------|-----------|----------|
| .gitignore | Thấp | Dự án cá nhân, dữ liệu tải về có thể tải lại được |
| Git LFS | Trung bình | Team chia sẻ model weights qua git |
| DVC | Cao | Thí nghiệm cần tái lập, dataset lớn, làm việc theo team |

Với khóa học này, `.gitignore` là đủ dùng. Hãy dùng DVC khi bạn cần tái lập chính xác các thí nghiệm trên nhiều máy khác nhau.

### Bước 8: Các mô hình lưu trữ (storage patterns)

**Local storage** phù hợp với các dataset dưới ~10 GB. Cache của HF xử lý việc này tự động.

**Cloud storage** dùng cho bất cứ thứ gì lớn hơn hoặc được chia sẻ giữa nhiều máy:

```python
import os

local_path = os.path.expanduser("~/.cache/huggingface/datasets/")

# s3_path = "s3://my-bucket/datasets/"
# gcs_path = "gs://my-bucket/datasets/"
```

DVC tích hợp trực tiếp với S3 và GCS:

```bash
dvc remote add -d myremote s3://my-bucket/dvc-store
dvc push
```

Với khóa học này, local storage là đủ dùng. Cloud storage chỉ trở nên cần thiết khi bạn fine-tune trên các remote GPU instance.

## Các Dataset Dùng Trong Khóa Học Này

| Dataset | Lessons | Kích thước | Dạy điều gì |
|---------|---------|------|----------------|
| IMDB | Tokenization, classification | 84 MB | Cơ bản về phân loại văn bản (text classification) |
| WikiText | Language modeling | 181 MB | Dự đoán next-token |
| SQuAD | QA systems | 35 MB | Question answering, spans |
| Common Crawl (subset) | Embeddings | Tùy biến | Xử lý văn bản quy mô lớn |
| MNIST | Vision basics | 21 MB | Nền tảng về phân loại ảnh |
| COCO (subset) | Multimodal | Tùy biến | Cặp ảnh, văn bản (image-text pairs) |

Bạn không cần tải hết toàn bộ các dataset này ngay bây giờ. Mỗi lesson sẽ chỉ rõ nó cần dataset nào.

## Áp Dụng

Chạy script tiện ích để kiểm tra mọi thứ hoạt động đúng:

```bash
python code/data_utils.py
```

Script này tải về một dataset nhỏ, chuyển đổi định dạng, chia (split) nó, và in ra một bản tóm tắt.

## Sản Phẩm Đầu Ra

Lesson này tạo ra:
- `code/data_utils.py` - tiện ích load và cache dữ liệu có thể tái sử dụng
- `outputs/prompt-data-helper.md` - prompt để tìm dataset phù hợp cho một tác vụ

## Bài Tập

1. Load dataset `glue` với config `mrpc` và kiểm tra 5 ví dụ đầu tiên
2. Stream dataset `c4` và đếm xem bạn có thể xử lý được bao nhiêu ví dụ trong 10 giây
3. Chuyển một dataset sang Parquet và so sánh kích thước file với CSV
4. Tạo một split 70/15/15 cho train/val/test với seed cố định và kiểm tra lại kích thước

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Nó thực sự nghĩa là gì |
|------|----------------|----------------------|
| Dataset split | "Dữ liệu training" | Một tập con có tên (train/val/test) được dùng ở các giai đoạn khác nhau của ML lifecycle |
| Streaming | "Load kiểu lười (lazily)" | Xử lý dữ liệu từng dòng một từ một nguồn từ xa mà không tải toàn bộ dataset về |
| Parquet | "CSV nén" | Một định dạng file dạng cột (columnar), được tối ưu cho truy vấn phân tích và hiệu quả lưu trữ |
| Arrow | "Dataframe nhanh" | Một định dạng dạng cột trong bộ nhớ, được thư viện datasets dùng nội bộ để đọc dữ liệu zero-copy |
| Git LFS | "Git cho file lớn" | Một extension lưu các file lớn ở bên ngoài git repo trong khi vẫn giữ pointer trong version control |
| DVC | "Git cho dữ liệu" | Một hệ thống version control cho dataset và model, tích hợp với cloud storage |
| Cache | "Đã tải về rồi" | Một bản sao cục bộ của dữ liệu đã lấy về trước đó, mặc định được lưu tại ~/.cache/huggingface/ |
