# Git & Collaboration

> Version control không phải là tùy chọn. Mọi thí nghiệm, mọi model, mọi bài học bạn xây dựng ở đây đều được theo dõi.

**Loại:** Học lý thuyết
**Ngôn ngữ:** --
**Kiến thức cần có trước:** Phase 0, Lesson 01
**Thời gian:** ~30 phút

## Mục Tiêu Học Tập

- Cấu hình git identity và sử dụng workflow hàng ngày gồm add, commit, và push
- Tạo và merge branch để cô lập các thí nghiệm mà không làm hỏng main
- Viết một `.gitignore` để loại trừ model checkpoint và các file nhị phân dung lượng lớn
- Duyệt commit history bằng `git log` để hiểu quá trình phát triển của project

## Vấn Đề

Bạn sắp viết hàng trăm file code trải dài qua 20 phase. Nếu không có version control, bạn sẽ mất công sức, làm hỏng những thứ không thể khôi phục, và không có cách nào để cộng tác với người khác.

Git là công cụ. GitHub là nơi lưu trữ code. Bài học này chỉ trình bày những gì bạn cần cho khóa học này, không hơn không kém.

## Khái Niệm

```mermaid
sequenceDiagram
    participant WD as Working Directory
    participant SA as Staging Area
    participant LR as Local Repo
    participant R as Remote (GitHub)
    WD->>SA: git add
    SA->>LR: git commit
    LR->>R: git push
    R->>LR: git fetch
    LR->>WD: git pull
```

Ba điều cần nhớ:
1. Lưu thường xuyên (`git commit`)
2. Push lên remote (`git push`)
3. Branch riêng cho mỗi thí nghiệm (`git checkout -b experiment`)

## Thực Hành

### Bước 1: Cấu hình git

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

### Bước 2: Workflow hàng ngày

```bash
git status
git add file.py
git commit -m "Add perceptron implementation"
git push origin main
```

### Bước 3: Dùng branch cho các thí nghiệm

```bash
git checkout -b experiment/new-optimizer

# ... thực hiện thay đổi, commit ...

git checkout main
git merge experiment/new-optimizer
```

### Bước 4: Làm việc với repo của khóa học này

```bash
git clone https://github.com/rohitg00/ai-engineering-from-scratch.git
cd ai-engineering-from-scratch

git checkout -b my-progress
# học qua từng bài, commit code của bạn
git push origin my-progress
```

## Ứng Dụng

Đối với khóa học này, bạn chỉ cần đúng các lệnh sau:

| Lệnh | Khi nào dùng |
|---------|------|
| `git clone` | Lấy repo của khóa học |
| `git add` + `git commit` | Lưu lại công việc của bạn |
| `git push` | Sao lưu lên GitHub |
| `git checkout -b` | Thử nghiệm mà không làm hỏng main |
| `git log --oneline` | Xem lại những gì bạn đã làm |

Chỉ vậy thôi. Bạn không cần rebase, cherry-pick, hay submodule cho khóa học này.

## Bài Tập

1. Clone repo này, tạo một branch tên `my-progress`, tạo một file, commit nó, rồi push lên
2. Tạo một `.gitignore` để loại trừ các file model checkpoint (`.pt`, `.pth`, `.safetensors`)
3. Xem commit history của repo này bằng `git log --oneline` và đọc xem các bài học đã được thêm vào như thế nào

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Commit | "Lưu lại" | Một bản snapshot của toàn bộ project tại một thời điểm |
| Branch | "Một bản sao" | Một con trỏ trỏ đến một commit, di chuyển tiến lên khi bạn làm việc |
| Merge | "Gộp code" | Lấy các thay đổi từ một branch và áp dụng chúng vào branch khác |
| Remote | "Đám mây" | Một bản sao của repo được host ở nơi khác (GitHub, GitLab) |
