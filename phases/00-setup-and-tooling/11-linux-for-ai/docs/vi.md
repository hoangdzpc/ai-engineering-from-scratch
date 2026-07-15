# Linux for AI

> Hầu hết AI chạy trên Linux. Bạn cần biết đủ để không bị mắc kẹt.

**Loại:** Học lý thuyết
**Ngôn ngữ:** --
**Điều kiện tiên quyết:** Phase 0, Lesson 01
**Thời gian:** ~30 phút

## Mục tiêu học tập

- Di chuyển trong hệ thống file của Linux và thực hiện các thao tác file cơ bản từ command line
- Quản lý quyền truy cập file bằng `chmod` và `chown` để xử lý lỗi "Permission denied"
- Cài đặt package hệ thống bằng `apt` và thiết lập một GPU box mới tinh cho công việc AI
- Nhận diện những khác biệt giữa macOS và Linux thường gây khó khăn cho developer khi làm việc trên máy remote

## Vấn đề

Bạn phát triển trên macOS hoặc Windows. Nhưng ngay khi SSH vào một cloud GPU box, thuê một instance Lambda, hoặc khởi tạo một máy EC2, bạn sẽ rơi vào môi trường Ubuntu. Terminal là giao diện duy nhất bạn có. Không có Finder, không có Explorer, không có GUI. Nếu bạn không thể di chuyển trong hệ thống file, cài đặt package, và quản lý process từ command line, bạn sẽ bị kẹt lại, vừa tốn tiền cho những giờ GPU chạy không, vừa phải google "cách giải nén file trên Linux".

Đây là một hướng dẫn sinh tồn. Nó bao quát chính xác những gì bạn cần để vận hành một máy Linux từ xa cho công việc AI. Không hơn không kém.

## Cấu trúc hệ thống file

Linux tổ chức mọi thứ dưới một root duy nhất, `/`. Không có `C:\` hay `/Volumes`. Đây là những thư mục bạn sẽ thực sự đụng tới:

```mermaid
graph TD
    root["/"] --> home["home/your-username/<br/>Your files — clone repos, run training"]
    root --> tmp["tmp/<br/>Temporary files, cleared on reboot"]
    root --> usr["usr/<br/>System programs and libraries"]
    root --> etc["etc/<br/>Config files"]
    root --> varlog["var/log/<br/>Logs — check when something breaks"]
    root --> mnt["mnt/ or /media/<br/>External drives and volumes"]
    root --> proc["proc/ and /sys/<br/>Virtual files — kernel and hardware info"]
```

Thư mục home của bạn là `~` hoặc `/home/your-username`. Gần như mọi việc bạn làm đều diễn ra ở đây.

## Các lệnh thiết yếu

Đây là 15 lệnh bao phủ 95% những gì bạn sẽ làm trên một GPU box từ xa.

### Di chuyển

```bash
pwd                         # Where am I?
ls                          # What's here?
ls -la                      # What's here, including hidden files with details?
cd /path/to/dir             # Go there
cd ~                        # Go home
cd ..                       # Go up one level
```

### File và thư mục

```bash
mkdir my-project            # Create a directory
mkdir -p a/b/c              # Create nested directories in one shot

cp file.txt backup.txt      # Copy a file
cp -r src/ src-backup/      # Copy a directory (recursive)

mv old.txt new.txt          # Rename a file
mv file.txt /tmp/           # Move a file

rm file.txt                 # Delete a file (no trash, it's gone)
rm -rf my-dir/              # Delete a directory and everything inside
```

`rm -rf` là vĩnh viễn. Không có undo. Hãy kiểm tra kỹ đường dẫn trước khi nhấn enter.

### Đọc file

```bash
cat file.txt                # Print entire file
head -20 file.txt           # First 20 lines
tail -20 file.txt           # Last 20 lines
tail -f log.txt             # Follow a log file in real time (Ctrl+C to stop)
less file.txt               # Scroll through a file (q to quit)
```

### Tìm kiếm

```bash
grep "error" training.log           # Find lines containing "error"
grep -r "learning_rate" .           # Search all files in current directory
grep -i "cuda" config.yaml          # Case-insensitive search

find . -name "*.py"                 # Find all Python files under current dir
find . -name "*.ckpt" -size +1G     # Find checkpoint files larger than 1GB
```

## Permissions (quyền truy cập)

Mỗi file trên Linux đều có một owner (chủ sở hữu) và các bit permission. Bạn sẽ gặp vấn đề này khi script không chạy được, hoặc bạn không thể ghi vào một thư mục.

```bash
ls -l train.py
# -rwxr-xr-- 1 user group 2048 Mar 19 10:00 train.py
#  ^^^             owner permissions: read, write, execute
#     ^^^          group permissions: read, execute
#        ^^        everyone else: read only
```

Các cách khắc phục thường gặp:

```bash
chmod +x train.sh           # Make a script executable
chmod 755 deploy.sh         # Owner: full, others: read+execute
chmod 644 config.yaml       # Owner: read+write, others: read only

chown user:group file.txt   # Change who owns a file (needs sudo)
```

Khi có thông báo "Permission denied", gần như luôn là vấn đề về permission. `chmod +x` hoặc `sudo` sẽ giải quyết được hầu hết trường hợp.

## Quản lý package (apt)

Ubuntu dùng `apt`. Đây là cách bạn cài đặt phần mềm ở cấp hệ thống.

```bash
sudo apt update             # Refresh the package list (always do this first)
sudo apt install -y htop    # Install a package (-y skips confirmation)
sudo apt install -y build-essential  # C compiler, make, etc. Needed by many Python packages
sudo apt install -y tmux    # Terminal multiplexer (keep sessions alive after disconnect)

apt list --installed        # What's installed?
sudo apt remove htop        # Uninstall
```

Các package thường gặp mà bạn sẽ cài trên một GPU box mới tinh:

```bash
sudo apt update && sudo apt install -y \
    build-essential \
    git \
    curl \
    wget \
    tmux \
    htop \
    unzip \
    python3-venv
```

## Users và sudo

Bạn thường đăng nhập với tư cách một user thông thường. Một số thao tác cần quyền root (admin).

```bash
whoami                      # What user am I?
sudo command                # Run a single command as root
sudo su                     # Become root (exit to go back, use sparingly)
```

Trên các instance cloud GPU, bạn thường là user duy nhất và đã có sẵn quyền sudo. Đừng chạy mọi thứ với tư cách root. Chỉ dùng sudo khi cần thiết.

## Processes và systemd

Khi training của bạn bị treo, hoặc bạn cần kiểm tra xem có gì đang chạy:

```bash
htop                        # Interactive process viewer (q to quit)
ps aux | grep python        # Find running Python processes
kill 12345                  # Gracefully stop process with PID 12345
kill -9 12345               # Force kill (use when graceful doesn't work)
nvidia-smi                  # GPU processes and memory usage
```

systemd quản lý các service (daemon chạy nền). Bạn sẽ dùng nó nếu chạy inference server:

```bash
sudo systemctl start nginx          # Start a service
sudo systemctl stop nginx           # Stop it
sudo systemctl restart nginx        # Restart it
sudo systemctl status nginx         # Check if it's running
sudo systemctl enable nginx         # Start automatically on boot
```

## Dung lượng ổ đĩa

Các GPU box thường có dung lượng đĩa hạn chế. Model và dataset lấp đầy nó rất nhanh.

```bash
df -h                       # Disk usage for all mounted drives
df -h /home                 # Disk usage for /home specifically

du -sh *                    # Size of each item in current directory
du -sh ~/.cache             # Size of your cache (pip, huggingface models land here)
du -sh /data/checkpoints/   # Check how big your checkpoints are

# Find the biggest space hogs
du -h --max-depth=1 / 2>/dev/null | sort -hr | head -20
```

Các cách tiết kiệm dung lượng thường gặp:

```bash
# Clear pip cache
pip cache purge

# Clear apt cache
sudo apt clean

# Remove old checkpoints you don't need
rm -rf checkpoints/epoch_01/ checkpoints/epoch_02/
```

## Networking

Bạn sẽ tải model, truyền file, và gọi API từ command line.

```bash
# Download files
wget https://example.com/model.bin                   # Download a file
curl -O https://example.com/data.tar.gz              # Same thing with curl
curl -s https://api.example.com/health | python3 -m json.tool  # Hit an API, pretty-print JSON

# Transfer files between machines
scp model.bin user@remote:/data/                     # Copy file to remote machine
scp user@remote:/data/results.csv .                  # Copy file from remote to local
scp -r user@remote:/data/checkpoints/ ./local-dir/   # Copy directory

# Sync directories (faster than scp for large transfers, resumes on failure)
rsync -avz --progress ./data/ user@remote:/data/
rsync -avz --progress user@remote:/results/ ./results/
```

Hãy dùng `rsync` thay vì `scp` cho bất cứ thứ gì có dung lượng lớn. Nó chỉ truyền những byte đã thay đổi và xử lý tốt các kết nối bị gián đoạn.

## tmux: Giữ session luôn sống

Khi bạn SSH vào một máy remote, việc gập laptop lại sẽ giết chết training run của bạn. tmux ngăn chuyện đó xảy ra.

```bash
tmux new -s train           # Start a new session named "train"
# ... start your training, then:
# Ctrl+B, then D            # Detach (training keeps running)

tmux ls                     # List sessions
tmux attach -t train        # Reattach to session

# Inside tmux:
# Ctrl+B, then %            # Split pane vertically
# Ctrl+B, then "            # Split pane horizontally
# Ctrl+B, then arrow keys   # Switch between panes
```

Luôn chạy các job training dài bên trong tmux. Luôn luôn.

## WSL2 cho người dùng Windows

Nếu bạn dùng Windows, WSL2 mang lại một môi trường Linux thực thụ mà không cần dual-boot.

```bash
# In PowerShell (admin)
wsl --install -d Ubuntu-24.04

# After restart, open Ubuntu from Start menu
sudo apt update && sudo apt upgrade -y
```

WSL2 chạy một kernel Linux thực sự. Mọi thứ trong bài học này đều hoạt động bên trong nó. Các file Windows của bạn nằm ở `/mnt/c/Users/YourName/` khi truy cập từ bên trong WSL.

GPU passthrough hoạt động khi driver NVIDIA được cài trên phía Windows. Hãy cài driver NVIDIA cho Windows (không phải bản Linux), và CUDA sẽ khả dụng bên trong WSL2.

## Những cạm bẫy: từ macOS sang Linux

Những điều sẽ khiến bạn vấp phải nếu bạn quen dùng macOS:

| macOS | Linux | Ghi chú |
|-------|-------|-------|
| `brew install` | `sudo apt install` | Đôi khi tên package khác nhau. `brew install htop` với `sudo apt install htop` hoạt động giống nhau, nhưng `brew install readline` với `sudo apt install libreadline-dev` thì không. |
| `open file.txt` | `xdg-open file.txt` | Nhưng bạn sẽ không có GUI trên một máy remote. Hãy dùng `cat` hoặc `less`. |
| `pbcopy` / `pbpaste` | Không có sẵn | Việc pipe vào/ra clipboard không tồn tại khi làm việc qua SSH. |
| `~/.zshrc` | `~/.bashrc` | macOS mặc định dùng zsh. Hầu hết server Linux dùng bash. |
| `/opt/homebrew/` | `/usr/bin/`, `/usr/local/bin/` | Các binary nằm ở những vị trí khác nhau. |
| `sed -i '' 's/a/b/' file` | `sed -i 's/a/b/' file` | sed trên macOS cần một chuỗi rỗng sau `-i`. Linux thì không. |
| Hệ thống file không phân biệt hoa thường | Hệ thống file phân biệt hoa thường | `Model.py` và `model.py` là hai file khác nhau trên Linux. |
| Ký tự xuống dòng `\n` | Ký tự xuống dòng `\n` | Giống nhau. Nhưng Windows dùng `\r\n`, thứ làm hỏng các bash script. Chạy `dos2unix` để sửa. |

## Thẻ tham khảo nhanh

```
Navigation:     pwd, ls, cd, find
Files:          cp, mv, rm, mkdir, cat, head, tail, less
Search:         grep, find
Permissions:    chmod, chown, sudo
Packages:       apt update, apt install
Processes:      htop, ps, kill, nvidia-smi
Services:       systemctl start/stop/restart/status
Disk:           df -h, du -sh
Network:        curl, wget, scp, rsync
Sessions:       tmux new/attach/detach
```

## Bài tập

1. SSH vào bất kỳ máy Linux nào (hoặc mở WSL2) và di chuyển tới thư mục home của bạn. Tạo một thư mục project, tạo ba file rỗng bên trong bằng `touch`, sau đó liệt kê chúng bằng `ls -la`.
2. Cài `htop` bằng apt, chạy nó, và xác định process nào đang chiếm nhiều bộ nhớ nhất.
3. Bắt đầu một session tmux, chạy `sleep 300` bên trong nó, detach, liệt kê các session, rồi reattach lại.
4. Dùng `df -h` để kiểm tra dung lượng đĩa còn trống, sau đó dùng `du -sh ~/.cache/*` để tìm ra thứ gì đang chiếm dung lượng trong cache của bạn.
5. Truyền một file từ máy local của bạn sang một máy remote bằng `scp`, sau đó thực hiện việc truyền tương tự bằng `rsync` và so sánh trải nghiệm.
