# FaceEdge V0.1.0-dev — Phase 0 only
**Chưa huấn luyện. Không dùng để mở khóa. Gate 0 PENDING.**

## 1. Laptop Windows
Giải nén ZIP vào `D:\SmartHome\face-edge` (ví dụ). Dùng PowerShell tại thư mục này. Không cài PyTorch lên Pi.

## 2. Pi 3B — kiểm tra môi trường
Từ PowerShell, `ssh smarthome@<IP_PI>` (IP lấy bằng `hostname -I` trên Pi). Trên Pi:
```bash
sudo apt update
sudo apt install -y python3-venv python3-opencv v4l-utils unzip
python3 --version
getconf LONG_BIT
v4l2-ctl --list-devices
free -h
vcgencmd measure_temp
vcgencmd get_throttled
```
Từ PowerShell tại thư mục chứa ZIP: `scp FaceEdge_V0.1.0-dev_Phase0.zip smarthome@<IP_PI>:~/`.
Trên Pi:
```bash
cd ~
unzip FaceEdge_V0.1.0-dev_Phase0.zip
cd face-edge
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m src.pi.check_environment --device /dev/video0
```
Kiểm tra video capture node theo `v4l2-ctl --list-devices`; đổi `--device` nếu cần. Không lưu ảnh. Trả 30/30 frames mới PASS camera. Nếu lỗi quyền: `ls -l /dev/video0; groups`; thêm user vào group video nếu cần, đăng nhập lại. Không chạy benchmark bằng sudo.

## 3. Colab — xuất ONNX FP32 và QDQ INT8
Upload ZIP lên Colab và chạy notebook `Phase0_Colab.ipynb` (nằm trong ZIP, mở bằng Upload notebook). GPU không cần cho Phase 0. Nếu chạy Terminal tương đương:
```bash
unzip FaceEdge_V0.1.0-dev_Phase0.zip
cd face-edge
python -m pip install -r requirements-train.txt
python -m pytest -q
python -m src.export.to_onnx
python -m src.export.quantize
python -m pip freeze > reports/colab_requirements.txt
```
Yêu cầu Python 3.10–3.12 và PyTorch >=2.5 (Colab có sẵn; không tự tải model). Nếu Python hiện tại mới hơn, dùng môi trường Python 3.11 hoặc wheel tương thích, ghi version; không thay version im lặng. Nếu pip thay NumPy, restart Colab runtime trước import. ONNX opset 17. `artifacts/{S,M,L}/fp32.onnx`, `int8.onnx`, `random.pt`, JSON logs. Export verifies PyTorch vs ORT 20 synthetic inputs. Quantization checks QDQ and INT8 weight initializers, logs synthetic cosine; no accuracy claim.

## 4. Runtime khác (chưa kiểm chứng tại đây)
TFLite: trong môi trường converter riêng trên Colab/Linux, theo hướng dẫn cài dependency tương thích của https://github.com/PINTO0309/onnx2tf (onnx2tf là công cụ chuyển đổi, không phải pretrained model). Không ép cài chung vào venv ORT nếu xung đột. Ghi `pip freeze` và version CLI. Tại root project chạy `python -m src.export.convert_tflite`. Script tạo calibration NHWC float [-1,1] và gọi CLI full-integer, lưu `fp32.tflite`, `int8.tflite`, log; nếu lỗi gửi log, không dùng file khác gắn nhãn INT8. Converter mới có thể tạo op version không tương thích TFLite 2.14; thử LiteRT nếu cần và ghi version.

ncnn: trên Colab/Linux x86_64, tải/build công cụ từ release ncnn/pnnx chính thức https://github.com/Tencent/ncnn/releases và https://github.com/pnnx/pnnx/releases. Cần pnnx hỗ trợ ONNX, ncnn2table hỗ trợ NPY `type=1` và ncnn2int8; dùng executable cùng phiên bản phù hợp; lưu release/version. Chạy:
```bash
python -m src.export.convert_ncnn --pnnx /absolute/path/pnnx --table /absolute/path/ncnn2table --int8 /absolute/path/ncnn2int8
```
Tham khảo https://github.com/Tencent/ncnn/wiki/quantized-int8-inference. Nếu CLI/build không có, ghi BLOCKED và gửi log. Chưa kiểm thử converter hai runtime tại host này. TFLite/ncnn không được coi là đã xuất thành công.

## 5. Chép mô hình sang Pi
Từ Colab (sau khi các lệnh export chạy xong): `zip -r FaceEdge_models.zip artifacts reports/` tại root, tải ZIP xuống laptop. Từ PowerShell: `scp FaceEdge_models.zip smarthome@<IP_PI>:~/face-edge/`. Trên Pi:
```bash
cd ~/face-edge
source .venv/bin/activate
unzip -o FaceEdge_models.zip
python -m pip install numpy==1.26.4
python -m pip install onnxruntime==1.20.1
python -m pip install tflite-runtime==2.14.0
python -m pip install ncnn
python -m pip freeze > reports/pi_requirements.txt
```
Cài mỗi runtime riêng, ghi lỗi nếu thiếu wheel. ORT 1.20.1 và TFLite 2.14.0 có wheel cp311 aarch64; ncnn chưa xác nhận wheel tương thích; nếu thiếu thử build official ARM64 Python bindings hoặc ghi BLOCKED. Không cài TensorFlow/PyTorch vào Pi. Có thể dùng `python -m pip install ai-edge-litert` thay TFLite nếu cần, ghi version. Dùng `--system-site-packages` để truy cập OpenCV apt; NumPy 1.x tránh ABI lỗi với tflite-runtime 2.14.

## 6. Benchmark
```bash
python -m src.pi.verify_runtime
python -m src.pi.benchmark --runtimes ort --precisions fp32 int8
python -m src.pi.benchmark --runtimes tflite ncnn --precisions fp32 int8
```
Hoặc chạy cả ba cùng lệnh `python -m src.pi.benchmark`. Mỗi tổ hợp process riêng, warmup 20, đo 200, threads 1/2/4, cùng dữ liệu synthetic. Báo cáo CSV, JSON raw samples và lỗi. Đo network + L2; không đo camera pipeline. RSS peak tính MiB của process, không phải RAM cả module. Kiểm tra điện áp/thermal qua vcgencmd; missing telemetry là không xác nhận được, không phải PASS. Không chạy tác vụ nặng đồng thời. Nếu có file thiếu, mỗi tổ hợp ghi ERROR. Cross-runtime verification kiểm tra cosine trên dữ liệu synthetic, không phải độ chính xác. Không gọi `--warmup`/`--iterations` khác mặc định cho Gate 0.

## 7. Gate 0
- Ít nhất một INT8 config có p95 <=500 ms (quy ước bảo thủ của Phase 0), phải chạy trên Pi 3B thực, không throttling hiện tại, đầu ra hợp lệ; xem xét độ ổn định, file size, RAM.
- Thử cả 3 runtime hoặc ghi blocker có bằng chứng; bảng đầy đủ 3 model × 3 runtime × 3 threads cho INT8; FP32 đối chứng.
- Gửi `reports/environment_*.json`, các `reports/pi_benchmark_*/summary.csv`, JSON/log tương ứng, `reports/runtime_verification.json`, `reports/pi_requirements.txt`, log export/quantize. Chưa chuyển Phase 1 trước khi review gate.
- Dữ liệu giả lập không được dùng để tuyên bố FAR/TAR, độ chính xác, khả năng mở khóa. No enrollment/recognition service in Phase 0. Không tải dữ liệu khuôn mặt chưa kiểm tra giấy phép.
