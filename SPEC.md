# Đặc tả cho agent AI: mô hình nhận diện khuôn mặt tự thiết kế trên Raspberry Pi 3B

Nov 5, 2026 · @Huynh An

Agent phải thiết kế, huấn luyện và đóng gói một mô hình nhận diện khuôn mặt do dự án tự xây dựng, chạy được trong thời gian thực trên Raspberry Pi 3B để mở cửa cho 5 đến 10 người dùng đã đăng ký. Tài liệu này là hợp đồng làm việc: đọc hết trước khi viết dòng mã đầu tiên.

## Mục tiêu và ràng buộc

**Bối cảnh.** Đồ án tốt nghiệp "Thiết kế và xây dựng hệ thống nhà thông minh ứng dụng IoT tích hợp nhận dạng khuôn mặt". Nhận dạng chạy ngay trên thiết bị biên, không gửi ảnh lên server. Phần việc của agent chỉ là module nhận dạng: từ ảnh camera đến kết luận "đây là ai" hoặc "người lạ". Các phần MQTT, web, khóa cửa do bên khác làm.

**Phần cứng đích.** Raspberry Pi 3B (CPU ARM Cortex-A53 4 nhân, RAM 1 GB, không GPU), Raspberry Pi OS 64-bit Lite, webcam USB. Huấn luyện chạy trên Google Colab hoặc Kaggle.

**Ràng buộc cứng: phải làm**

1. Mạng trích đặc trưng do chính dự án thiết kế và huấn luyện từ đầu, khởi tạo ngẫu nhiên.
2. Hàm mất mát dựa trên biên góc (ArcFace). So sánh thêm CosFace hoặc AdaFace nếu còn thời gian.
3. Chạy được dưới dạng INT8 trên Pi 3B, và đo tốc độ trên chính Pi 3B.
4. Ảnh khuôn mặt không rời thiết bị: vector đặc trưng được lưu mã hóa, ảnh đăng ký bị xóa ngay.
5. Chia dữ liệu huấn luyện và kiểm thử theo từng người, không theo từng ảnh.
6. Mọi số liệu trong báo cáo phải đến từ lần chạy thật, có log đi kèm.

**Ràng buộc cứng: không được làm**

1. Không dùng FaceNet, MobileFaceNet hay bất kỳ mạng nhận dạng khuôn mặt huấn luyện sẵn nào, kể cả làm trọng số khởi tạo, làm mạng "thầy" hoặc lấy từ thư viện (InsightFace, dlib, face\_recognition, DeepFace và tương tự).
2. Không sao chép cấu trúc mạng của MobileFaceNet. Được dùng kỹ thuật chung (depthwise convolution, inverted residual) nhưng phải tự thiết kế và ghi lại lý do từng lựa chọn.
3. Không đưa ảnh mặt của người thật lên dịch vụ bên ngoài khi chưa có sự đồng ý của họ.
4. Không dùng tập dữ liệu có giấy phép không cho phép dùng học thuật.
5. Detector khuôn mặt có sẵn (ví dụ YuNet) chỉ dùng để phát hiện, không dùng để nhận dạng.&#32;

**Mục tiêu hiệu năng khởi điểm.** Các số này là đề xuất, chưa đo; agent phải báo lại nếu thấy không thực tế trên Pi 3B.

| Chỉ tiêu | Mục tiêu khởi điểm |
| --- | --- |
| Thời gian xử lý một khuôn mặt (căn chỉnh, mạng, so khớp) | Không quá 1 giây |
| Tổng từ lúc thấy mặt đến quyết định mở khóa | Không quá 2 giây |
| Dung lượng mô hình INT8 | Dưới 5 MB |
| RAM của module nhận dạng | Dưới 300 MB |
| Nhận nhầm người lạ (FAR) tại cửa | Không quá 1%, càng thấp càng tốt |
| Nhận đúng người đã đăng ký khi đủ sáng | Từ 95% trở lên tại FAR trên |

## Quy tắc làm việc dành cho agent

Agent làm theo từng giai đoạn, chạy mã thật, dừng và báo cáo ở mỗi cổng nghiệm thu, và không bao giờ bịa số liệu.

1. **Theo thứ tự giai đoạn 0 đến 5.** Mỗi giai đoạn kết thúc bằng một cổng nghiệm thu (ghi cuối mỗi giai đoạn). Qua cổng thì báo cáo cho người dùng rồi mới sang giai đoạn sau.
2. **Chạy thật mọi thứ chạy được.** Không viết "kết quả dự kiến" thành số liệu. Nếu không chạy được (thiếu GPU, thiếu Pi), nói rõ là chưa chạy và đưa lệnh để người dùng tự chạy.
3. **Mọi con số đi kèm nguồn gốc.** Độ chính xác, thời gian, RAM phải ghi kèm lệnh chạy, phiên bản mã, seed, thời điểm và nơi chạy (ví dụ Colab T4, Pi 3B). Lưu log vào thư mục `reports/`.
4. **Tái lập được.** Cố định seed, ghi phiên bản thư viện, lưu cấu hình mỗi lần huấn luyện bằng tệp YAML.
5. **Không tự lừa mình.** Kiểm tra rò rỉ dữ liệu (không có người nào xuất hiện ở cả huấn luyện lẫn kiểm thử), kiểm tra hàm mất mát có giảm, kiểm tra quá khớp bằng tập xác thực.
6. **Không đạt thì báo ngay.** Nêu nguyên nhân khả dĩ và hai đến ba phương án xử lý. Không tự hạ chỉ tiêu một cách im lặng.
7. **Ghi nhật ký thiết kế** vào `docs/design_log.md`: lựa chọn, lý do, kết quả thực nghiệm. Người dùng cần tài liệu này để bảo vệ đồ án.
8. **Hỏi người dùng** khi gặp: giấy phép dữ liệu không rõ, cần ảnh người thật, hoặc quyết định nằm ngoài phạm vi tài liệu này.
9. **Mã đơn giản.** Chú thích tiếng Việt cho phần quan trọng, có kiểm thử đơn vị cho tiền xử lý và so khớp.
10. **Báo cáo ngắn sau mỗi giai đoạn:** đã làm gì, số liệu thật, rủi ro, việc tiếp theo.

## Môi trường và cấu trúc dự án

Huấn luyện bằng PyTorch trên Colab hoặc Kaggle, xuất sang ONNX rồi sang runtime chạy trên Pi; mã chia thành thư viện dùng chung, phần huấn luyện và module chạy trên Pi.

| Nơi chạy | Công cụ |
| --- | --- |
| Huấn luyện (Colab, Kaggle, GPU) | Python 3.10 trở lên, PyTorch, torchvision, NumPy, OpenCV, PyYAML, scikit-learn, matplotlib; log bằng TensorBoard hoặc CSV |
| Xuất mô hình | ONNX, onnxruntime để kiểm tra; chuyển sang TFLite hoặc ncnn khi cần |
| Pi 3B | Raspberry Pi OS 64-bit Lite, Python 3 venv, thử lần lượt TFLite, ONNX Runtime, ncnn; OpenCV, NumPy; không cài môi trường desktop |

Runtime nào được chọn do số đo trên Pi 3B quyết định, không chọn theo cảm tính.

**Cấu trúc thư mục**

```
face-edge/
  configs/             # YAML: dữ liệu, mô hình, huấn luyện
  data/                # không đưa lên Git: raw, aligned, splits
  docs/design_log.md   # nhật ký thiết kế
  reports/             # log, bảng số liệu, biểu đồ, kết quả đo trên Pi
  src/
    common/            # căn chỉnh, tiền xử lý, tăng cường, chỉ số
    models/            # kiến trúc mạng, hàm mất mát (arcface.py)
    train/             # train.py, eval.py, distill.py (tùy chọn)
    export/            # to_onnx.py, quantize.py, verify_export.py
    pi/                # face_service.py, enroll.py, matcher.py, benchmark.py
  tests/               # kiểm thử đơn vị
  requirements-train.txt
  requirements-pi.txt
```

**Quy tắc cấu trúc**

1. Tiền xử lý và căn chỉnh dùng cùng một hàm trong `src/common/` cho cả huấn luyện lẫn Pi. Tiền xử lý khác nhau giữa hai nơi là nguyên nhân phổ biến làm mất độ chính xác sau khi triển khai.
2. Dữ liệu và trọng số lớn không đưa lên Git. Lưu cùng một file danh sách người dùng cho tập huấn luyện, xác thực, kiểm thử trong `data/splits/`.
3. Mỗi lần huấn luyện lưu cấu hình, seed, log và trọng số tốt nhất vào một thư mục riêng theo thời gian.

## Giai đoạn 0 và 1: đo tốc độ và chuẩn bị dữ liệu

Do tốc độ kiến trúc trên Pi bằng trọng số ngẫu nhiên trước khi tốn công huấn luyện, rồi chuẩn bị dữ liệu chia theo người.

### Giai đoạn 0: đo tốc độ kiến trúc (làm trước khi huấn luyện): Ở Giai đoạn này triễn khai và hướng dẫn người dùng thực hiện triễn khai:

Mục đích: biết cấu hình mạng nào đủ nhanh trên Pi 3B, tránh huấn luyện xong mới thấy quá chậm.

1. Viết 3 đến 4 cấu hình mạng ứng viên (nhỏ, vừa, lớn) theo đặc tả ở giai đoạn 2, khởi tạo ngẫu nhiên.
2. Xuất ONNX rồi lượng tử hóa INT8. Ở bước này dữ liệu hiệu chuẩn lấy ảnh mặt bất kỳ là đủ: chỉ đo tốc độ, chưa đo độ chính xác.
3. Chép sang Pi 3B và chạy `src/pi/benchmark.py`: 20 lần khởi động rồi 200 lần đo; thử 1, 2, 4 luồng; thử từng runtime (TFLite, ONNX Runtime, ncnn).
4. Ghi lại: thời gian trung bình, trung vị, p95 (ms), RAM đỉnh, nhiệt độ CPU trước và sau, có bị giảm xung không (`vcgencmd get_throttled`).

**Cổng nghiệm thu 0.** Có bảng số đo (cấu hình, runtime, số luồng) và ít nhất một cấu hình có thời gian suy luận mạng cho một khuôn mặt không quá khoảng 500 ms (đề xuất, để chừa chỗ cho phát hiện và căn chỉnh). Nếu không cấu hình nào đạt, dừng lại và báo người dùng các lựa chọn: giảm kích thước ảnh vào, giảm độ sâu mạng, hoặc nâng phần cứng.

### Giai đoạn 1: dữ liệu

1. **Nguồn huấn luyện.** Tập công khai (ví dụ CASIA-WebFace). Thêm dữ liệu châu Á nếu được phép**.** Có các tập công khai như Asian-Celeb, hoặc tập có nhiều danh tính châu Á trong bộ lớn (WebFace, Glint360K tùy giấy phép). Cần kiểm tra giấy phép và điều kiện của khách trước khi dùng. Kiểm tra giấy phép và việc tập còn được cung cấp, ghi vào `docs/datasets.md`. Nếu không tải được hoặc giấy phép không rõ, dừng và hỏi người dùng.&#32;
2. **Tập xác thực chuẩn.** LFW, CFP-FP, AgeDB-30 (nếu có) để theo dõi chất lượng mạng, tuyệt đối không dùng để huấn luyện.
3. **Dữ liệu tại cửa.** Người dùng thu ảnh 5 đến 10 người, mỗi người ít nhất 30 ảnh (đề xuất) ở nhiều điều kiện: sáng, tối, ngược sáng, nghiêng, đeo kính, khẩu trang. Chụp bằng đúng webcam và vị trí cửa. Agent viết `collect_door_data.py` chụp tự động theo hướng dẫn trên màn hình. Dữ liệu này chỉ dùng cục bộ và phải có sự đồng ý của từng người. Thêm ảnh của ít nhất 5 người lạ (không đăng ký) để chọn ngưỡng.
4. **Tiền xử lý.** Phát hiện mặt và 5 điểm mốc, căn chỉnh bằng phép biến đổi tương tự về mẫu chuẩn 112 × 112, dùng chung một hàm. Bỏ ảnh không phát hiện được mặt hoặc quá mờ (ngưỡng phương sai Laplacian chọn từ dữ liệu), ghi số lượng bị loại.
5. **Làm sạch.** Loại ảnh trùng lặp bằng mã bam ảnh; loại định danh có dưới 5 ảnh.
6. **Chia dữ liệu theo người.** Tập xác thực và kiểm thử không trùng người với huấn luyện. Viết kiểm thử tự động chứng minh không giao nhau, lưu danh sách chia vào `data/splits/`.
7. **Tăng cường dữ liệu (chỉ cho huấn luyện).** Lật ngang; cắt và phóng thu ngẫu nhiên nhẹ; đổi độ sáng, tương phản, gamma; làm mờ Gauss và mờ chuyển động; giảm độ phân giải rồi phóng lại; che ngẫu nhiên một vùng (kính, khẩu trang) với xác suất nhỏ; xoay nhẹ trong khoảng 10 độ. Xác suất từng phép cấu hình được trong YAML.

**Cổng nghiệm thu 1.** Có thống kê dữ liệu (số người, số ảnh trước và sau lọc), kiểm thử không rò rỉ người đạt, ảnh mẫu trước và sau căn chỉnh lưu trong `reports/`.

## Giai đoạn 2: mô hình và huấn luyện

Tự thiết kế mạng CNN nhỏ, huấn luyện bằng ArcFace, so với baseline cổ điển, và chỉ làm chưng cất khi mạng cơ bản đã chạy được trên Pi. Các con số dưới đây là điểm khởi đầu đề xuất, phải chỉnh theo thực nghiệm.

### Kiến trúc mạng (tự thiết kế)

- **Đầu vào:** ảnh RGB đã căn chỉnh 112 × 112 (thử thêm 96 × 96), chuẩn hóa về khoảng từ -1 đến 1.
- **Đầu ra:** vector 128 chiều (thử thêm 64 và 256), chuẩn hóa L2.
- **Khối cơ bản:** residual hoặc inverted bottleneck với depthwise separable convolution; thử vài hệ số mở rộng.
- **Kích hoạt:** ReLU hoặc ReLU6, thân thiện với INT8 và nhanh trên CPU. Tránh hàm kích hoạt đắt (hard-swish, SE) trừ khi đo cho thấy đáng.
- **Chuẩn hóa:** BatchNorm, gộp vào convolution khi xuất mô hình.
- **Đầu mạng:** so sánh (a) global average pooling cộng lớp fully connected với (b) global depthwise convolution cộng fully connected. Đây là kỹ thuật chung; ghi rõ nguồn và giữ lựa chọn tốt hơn theo thực nghiệm.
- **Ngân sách khởi điểm:** dưới khoảng 1 triệu tham số và dưới khoảng 100 triệu phép nhân cộng (MACs). Điều chỉnh theo kết quả giai đoạn 0.
- **Ghi nhật ký thiết kế:** sơ đồ khối, số tham số, MACs, lý do từng lựa chọn. Tạo 3 cấu hình nhỏ, vừa, lớn trong YAML, trùng với các cấu hình đã đo ở giai đoạn 0.

### Hàm mất mát và huấn luyện

- **ArcFace:** scale s = 64 (nếu không hội tụ thử 30), margin m = 0,5, tăng dần margin từ 0 lên 0,5 trong vài epoch đầu để mạng nhỏ hội tụ dễ hơn. Nếu dữ liệu nhiễu, thử sub-center ArcFace.
- **Tối ưu:** SGD momentum 0,9 (nesterov), tốc độ học khởi đầu 0,1 với batch 256, warm-up 1 đến 2 epoch rồi giảm dần theo cosine; weight decay thử 5e-4 và 1e-4.
- **Tài nguyên:** mixed precision (AMP) để chạy nhanh trên GPU T4; giảm batch nếu thiếu bộ nhớ GPU.
- **Số epoch:** bắt đầu 30 đến 40 epoch, dừng sớm theo độ chính xác xác thực.
- **Đánh giá mỗi epoch** trên LFW và CFP-FP (xác minh 10-fold), lưu checkpoint tốt nhất.
- **Colab, Kaggle bị ngắt phiên:** lưu checkpoint mỗi epoch và hỗ trợ tiếp tục huấn luyện (resume).
- **Lặp lại:** mỗi cấu hình chạy ít nhất 1 seed; cấu hình tốt nhất chạy 3 seed để báo cáo trung bình và độ lệch.

### Baseline bắt buộc

LBPH (OpenCV) và HOG cộng PCA/LDA cộng SVM, chạy trên cùng tập chia và cùng ảnh đã căn chỉnh, để làm đối chứng.

### Tùy chọn (chỉ khi cổng 0 đạt và còn thời gian)

1. **Chưng cất:** tự huấn luyện một mạng "thầy" lớn hơn (cùng họ nhưng rộng hơn, khởi tạo ngẫu nhiên, không dùng trọng số có sẵn), rồi chưng cất sang mạng nhỏ bằng mất mát kết hợp ArcFace và khoảng cách cosine giữa vector. Báo cáo mức cải thiện.
2. **So sánh hàm mất mát:** CosFace hoặc AdaFace.
3. **Huấn luyện nhận biết lượng tử hóa (QAT):** nếu giai đoạn 3 cho thấy lượng tử hóa sau huấn luyện làm tụt độ chính xác đáng kể.

**Cổng nghiệm thu 2.** Có đường cong mất mát và độ chính xác xác thực; mạng tốt nhất vượt rõ baseline trên tập kiểm thử chia theo người; nhật ký thiết kế ghi đủ lựa chọn và kết quả.

## Giai đoạn 3: lượng tử hóa, xuất mô hình, đo trên Pi

Đưa mạng tốt nhất sang INT8, chứng minh độ chính xác không tụt đáng kể, rồi đo trên Pi 3B. Ngưỡng chấp nhận dưới đây là đề xuất.

1. **Xuất ONNX** từ checkpoint tốt nhất (opset 13 trở lên), bỏ lớp ArcFace và chỉ giữ mạng đến vector, gộp BatchNorm. Chạy `verify_export.py` trên 100 ảnh để chứng minh đầu ra ONNX khớp PyTorch (sai lệch tối đa rất nhỏ ở FP32).
2. **Lượng tử hóa sau huấn luyện (PTQ) INT8 tĩnh.** Dữ liệu hiệu chuẩn 300 đến 1000 ảnh mặt đã căn chỉnh, lấy từ chính webcam tại cửa, không dùng ảnh của tập kiểm thử. Thử lượng tử hóa theo từng kênh cho trọng số.
3. **So sánh FP32 và INT8** trên tập kiểm thử: độ chính xác xác minh, TAR tại FAR cố định, và độ giống cosine giữa vector FP32 và INT8 của cùng một ảnh (trung bình và thấp nhất). Mức chấp nhận đề xuất: INT8 kém FP32 không quá khoảng 1 điểm phần trăm.
4. **Nếu tụt nhiều hơn**, thử lần lượt: bỏ lượng tử hóa ở lớp cuối, hiệu chuẩn bằng nhiều dữ liệu hơn, rồi huấn luyện nhận biết lượng tử hóa (QAT).
5. **Chuyển sang định dạng runtime** đã chọn ở cổng 0 (TFLite, hoặc ncnn nếu nhanh hơn) và kiểm tra lại độ giống với bản ONNX.
6. **Chép sang Pi 3B và đo lại** bằng `benchmark.py` với mô hình đã huấn luyện: thời gian, RAM, và nhiệt độ trong 10 phút chạy liên tục, có bị giảm xung không.
7. **Kiểm tra nhất quán giữa Pi và máy huấn luyện:** cùng một ảnh mẫu cho vector có độ giống cosine từ khoảng 0,99 trở lên giữa hai nơi. Nếu thấp hơn, tìm lỗi tiền xử lý trước khi kết luận là do lượng tử hóa.

**Cổng nghiệm thu 3.** Có file mô hình INT8 dưới 5 MB, báo cáo FP32 so với INT8, số đo trên Pi (trung bình, p95, RAM, nhiệt độ) đạt ngân sách của giai đoạn 0, hoặc có báo cáo rõ lý do không đạt kèm các phương án.

## Giai đoạn 4: đăng ký, so khớp, ngưỡng và giao diện module trên Pi

Module trên Pi nhận khung hình và trả về "người dùng X" hoặc "người lạ" kèm độ tin cậy; mọi ngưỡng đều chọn từ dữ liệu thật tại cửa. Các giá trị mặc định dưới đây là đề xuất khởi điểm.

### Thích nghi với camera tại cửa (tùy chọn)

Nếu độ chính xác trên dữ liệu tại cửa thấp hơn nhiều so với tập chuẩn, tinh chỉnh mạng với tốc độ học nhỏ bằng ảnh chụp tại cửa của những người **không** nằm trong nhóm kiểm thử, để mạng quen với camera và ánh sáng. Tuyệt đối không tinh chỉnh bằng ảnh của người sẽ dùng để kiểm thử. Sau khi tinh chỉnh, lặp lại giai đoạn 3.

### Đăng ký người dùng (`enroll.py`)

1. Nhận lệnh đăng ký kèm mã người dùng.
2. Với mỗi khung hình: phát hiện mặt và kiểm tra chất lượng (đúng một khuôn mặt, chiều rộng mặt tối thiểu khoảng 80 px, độ nét trên ngưỡng, độ sáng trong khoảng cho phép, góc nghiêng ước lượng từ 5 điểm mốc nằm trong giới hạn).
3. Hướng dẫn tư thế lần lượt: nhìn thẳng, quay nhẹ trái, quay nhẹ phải, ngẩng, cúi. Thu từ 5 đến 10 mẫu đạt, các mẫu cách nhau đủ xa về thời gian.
4. Mỗi mẫu cho một vector 128 chiều, chuẩn hóa L2.
5. Kiểm tra nhất quán: độ giống cosine trung bình giữa các mẫu của cùng một người phải trên ngưỡng nội bộ (chọn từ dữ liệu); loại mẫu lệch và chụp lại.
6. Kiểm tra trùng: vector trung bình không được quá giống người đã đăng ký; nếu có thì trả lỗi "nghi trùng với người dùng X" để quản trị viên xem lại.
7. Lưu vào SQLite: mã người dùng, từng vector mẫu, vector trung bình, số mẫu, thời điểm, phiên bản mô hình. Mã hóa trường vector (ví dụ AES-GCM), khóa đọc từ biến môi trường hoặc file riêng có quyền hạn chế, không để trong mã nguồn.
8. Xóa mọi ảnh tạm khỏi đĩa và bộ nhớ ngay sau khi tính xong vector. Log không chứa ảnh.
9. Trả kết quả thành công hoặc thất bại kèm lý do.

### So khớp (`matcher.py`)

- Nạp vector của mọi người dùng đang hoạt động vào RAM khi khởi động, cập nhật khi có thay đổi.
- Với vector truy vấn, điểm của từng người là trung bình hai điểm cosine cao nhất trong các mẫu của người đó (thử thêm cách lấy cao nhất, chọn cách tốt hơn bằng thực nghiệm).
- Gọi s1 là điểm cao nhất, s2 là điểm cao nhất của một người khác. Khung được chấp nhận khi s1 ≥ T\_accept **và** s1 − s2 ≥ T\_margin; ngược lại coi là "không chắc".
- Quyết định cuối theo cửa sổ N khung gần nhất (mặc định N = 5): nếu ít nhất K khung (mặc định K = 3) cùng chấp nhận một người thì mở. Hết thời gian chờ (mặc định 3 giây) mà không đủ thì kết luận người lạ hoặc không nhận ra.
- Đếm số lần từ chối liên tiếp. Vượt ngưỡng cấu hình (mặc định 5) thì tạm dừng nhận dạng trong thời gian chờ (mặc định 30 giây) và phát sự kiện cảnh báo.

### Chọn ngưỡng (`calibrate_threshold.py`)

1. Dùng dữ liệu tại cửa: cặp cùng người (genuine) và cặp khác người hoặc người lạ (impostor), ở mức từng khung.
2. Vẽ ROC, tính EER; chọn T\_accept tại FAR mục tiêu ở mức khung (không quá 1%). Bỏ phiếu nhiều khung sẽ làm FAR ở mức quyết định thấp hơn nhiều; **phải đo thật** FAR và FRR ở cả hai mức.
3. Chọn T\_margin bằng cách quét giá trị trên tập kiểm thử.
4. Lưu ngưỡng vào `config.yaml` cùng phiên bản mô hình. Đổi mô hình thì phải chọn lại ngưỡng.

### Giao diện module (để nhóm khác tích hợp)

```python
class FaceService:
    def __init__(self, config_path: str): ...
    def enroll(self, user_id: str) -> EnrollResult: ...
    def delete_user(self, user_id: str) -> None: ...
    def set_user_active(self, user_id: str, active: bool) -> None: ...
    def recognize_stream(self, camera) -> Iterator[Decision]: ...

Decision = {
    'event_id': str,        # UUID
    'timestamp': str,       # ISO 8601
    'user_id': str | None,  # None nếu là người lạ
    'score': float,         # s1
    'margin': float,        # s1 - s2
    'result': 'accepted' | 'rejected',
    'reason': 'ok' | 'below_threshold' | 'low_margin' | 'inactive'
              | 'expired' | 'low_quality' | 'cooldown',
    'latency_ms': int,
}
```

Module **không** điều khiển khóa và **không** dùng mạng. Nhóm tích hợp nhận `Decision` rồi gọi relay hoặc servo và gửi MQTT. Module không lưu ảnh (tùy chọn lưu ảnh thu nhỏ của người lạ mặc định tắt).

**Cổng nghiệm thu 4.** Có kiểm thử đơn vị cho đăng ký, so khớp và chọn ngưỡng. Demo trên Pi: đăng ký 3 người, nhận đúng từng người, từ chối người lạ. Chạy liên tục 1 giờ không tăng RAM bất thường (ghi RAM đầu và cuối). Log `Decision` đúng định dạng.

## Giai đoạn 5: đánh giá và thực nghiệm

Đánh giá theo ba cấp (mạng, module trên Pi, hệ thống tại cửa) và làm bảng thực nghiệm so sánh để chứng minh từng lựa chọn thiết kế. Với chỉ 5 đến 10 người dùng, mọi kết luận phải thận trọng và nêu rõ cỡ mẫu.

### Giao thức đánh giá

1. **Chia theo người.** Không dùng tập kiểm thử để chọn siêu tham số hay ngưỡng; dùng tập xác thực và tập hiệu chuẩn riêng. Chạy tập kiểm thử đúng một lần ở cuối.
2. **Mức mạng** (LFW, CFP-FP, AgeDB-30 nếu có): độ chính xác xác minh 10-fold, ROC, EER, TAR tại FAR 1e-2 và 1e-3 nếu đủ dữ liệu.
3. **Mức tại cửa** (dữ liệu chụp bằng webcam thật):
   - Xác minh theo khung: ROC, EER, FAR, FRR.
   - Nhận dạng tập đóng: độ chính xác top-1 trên người đã đăng ký.
   - Từ chối tập mở: tỷ lệ người lạ bị nhận nhầm và tỷ lệ chủ nhà bị từ chối ở cấp quyết định (sau bỏ phiếu nhiều khung).
   - Theo điều kiện: bảng riêng cho sáng, tối, ngược sáng, nghiêng mặt, đeo kính, khẩu trang, và khoảng cách 0,5 m, 1 m, 1,5 m.
4. **Mức hệ thống trên Pi:** thời gian từ lúc thấy mặt đến `Decision` (trung bình và p95) trên ít nhất 50 lần; RAM; nhiệt độ và giảm xung khi chạy 1 giờ; số khung hình mỗi giây; độ ổn định.
5. **Khoảng tin cậy.** Với tập nhỏ, báo cáo khoảng tin cậy (bootstrap theo người) thay vì chỉ một con số, kèm số người và số ảnh.

### Bảng thực nghiệm so sánh bắt buộc

| Thực nghiệm | Mục đích | Chỉ số báo cáo |
| --- | --- | --- |
| LBPH, HOG + SVM | Đối chứng cổ điển | EER, TAR tại FAR cố định, cùng tập chia |
| Mạng nhỏ, vừa, lớn | Chọn cấu hình theo đánh đổi tốc độ và độ chính xác | Độ chính xác, MACs, ms trên Pi |
| Đầu mạng GAP và GDC | Chọn đầu mạng | Độ chính xác xác thực |
| Ảnh vào 112 và 96 | Tốc độ và độ chính xác | Độ chính xác, ms trên Pi |
| Có và không tăng cường dữ liệu | Hiệu quả tăng cường | Độ chính xác theo điều kiện |
| Có và không warm-up margin | Hội tụ của mạng nhỏ | Đường cong huấn luyện, độ chính xác |
| FP32, INT8 (PTQ), QAT nếu làm | Cái giá của lượng tử hóa | Độ chính xác, kích thước, ms trên Pi |
| Có và không chưng cất (nếu làm) | Hiệu quả chưng cất | Độ chính xác |
| Có và không bỏ phiếu nhiều khung | Giảm sai ở cấp quyết định | FAR, FRR cấp quyết định |
| Có và không kiểm tra biên s1 − s2 | Tránh nhầm giữa hai người giống nhau | FAR cấp quyết định |

### Kiểm tra bảo mật cơ bản

- Ảnh in và màn hình điện thoại trước camera: ghi tỷ lệ bị chấp nhận. Nếu chưa có chống giả mạo thì đây là hạn chế đã biết, phải ghi rõ trong báo cáo.
- Thử với người có nét giống nhau (nếu có) và người đeo kính, khẩu trang.
- Theo dõi lưu lượng mạng của module khi chạy, xác nhận không có kết nối ra ngoài và ảnh không rời thiết bị.

### Báo cáo

Mọi bảng và biểu đồ kèm script tạo lại từ `reports/*.csv`. Cần có: đường ROC, bảng thực nghiệm trên, biểu đồ độ chính xác theo ms trên Pi cho các cấu hình.

**Cổng nghiệm thu 5.** Có đủ bảng và hình ở trên, mọi con số có nguồn; kèm tóm tắt một trang: kết quả so với mục tiêu ban đầu (đạt hay không), các hạn chế, đề xuất tiếp theo.

## Tiêu chí nghiệm thu và đầu ra bàn giao

Các ngưỡng dưới đây là đề xuất khởi đầu; chốt lại sau Giai đoạn 0 và sau khi có số đo thực tế trên Pi 3B.

### Tiêu chí nghiệm thu

| Nhóm | Tiêu chí (đề xuất) |
| --- | --- |
| Ràng buộc | Không dùng mô hình nhận dạng pretrained; toàn bộ kiến trúc, huấn luyện, lượng tử hóa là mã tự viết và tái lập được |
| Riêng tư | Nhận dạng hoàn toàn trên Pi, ảnh khuôn mặt không rời thiết bị, hoạt động khi mất mạng |
| Độ chính xác | Chủ nhà bị từ chối ở cấp quyết định ≤ \~5%; người lạ bị nhận nhầm ≤ \~1% (ghi rõ cỡ mẫu và khoảng tin cậy) |
| Tốc độ | Từ thấy mặt đến quyết định ≤ \~1,5 s (p95); một lần suy luận mạng ≤ \~500 ms trên Pi 3B |
| Ổn định | Chạy liên tục 1 giờ không treo, không tràn RAM, nhiệt độ dưới ngưỡng giảm xung |
| Tái lập | Một lệnh huấn luyện lại và một lệnh đánh giá cho ra lại bảng kết quả (cố định seed, ghi phiên bản thư viện) |
| Tài liệu | Giải thích được từng lựa chọn thiết kế bằng số liệu thực nghiệm |

Nếu một tiêu chí không đạt, agent phải báo cáo số thực, nguyên nhân nghi ngờ và phương án (đổi cấu hình, thêm dữ liệu, nâng phần cứng), không được sửa ngưỡng để số đẹp hơn.

### Danh sách đầu ra bàn giao

1. Mã nguồn trong `face-edge/` theo đúng cấu trúc đã nêu, có `README` hướng dẫn cài đặt và chạy.
2. Trọng số và mô hình: FP32 (`.pt` và `.onnx`) và INT8 dùng trên Pi, kèm file cấu hình và checksum.
3. Script huấn luyện, đánh giá, xuất mô hình, lượng tử hóa, benchmark trên Pi, `enroll.py`, `calibrate_threshold.py`.
4. Module `FaceService` theo đúng giao diện `Decision`, có kiểm thử đơn vị cho `matcher`.
5. Bộ báo cáo trong `reports/`: ROC, bảng thực nghiệm, biểu đồ độ chính xác theo độ trễ, báo cáo benchmark Pi, tóm tắt một trang.
6. Nhật ký thí nghiệm (`EXPERIMENTS.md`): cấu hình, kết quả, kết luận của từng lần chạy, kể cả lần thất bại.
7. Ghi chú nguồn dữ liệu và giấy phép; mẫu đồng ý thu thập ảnh khuôn mặt; hướng dẫn xóa dữ liệu người dùng.
8. Dữ liệu cửa đã gỡ định danh (hoặc nêu rõ không chia sẻ) và danh sách phiên bản thư viện.

### Mức độ hỗ trợ viết báo cáo đồ án

Agent chuẩn bị sẵn nội dung kỹ thuật cho chương nhận dạng khuôn mặt: kiến trúc mạng, hàm mất ArcFace, quy trình lượng tử hóa, kết quả thực nghiệm, hạn chế. Người thực hiện đọc, hiểu và viết lại bằng lời của mình để có thể trả lời hội đồng.

## Prompt khởi động cho agent

Dán đoạn dưới đây vào agent, kèm toàn bộ bản đặc tả này (đặt thành file `SPEC.md` trong thư mục dự án).

```text
Bạn là kỹ sư ML nhúng. Hãy đọc toàn bộ SPEC.md trước khi làm gì.
Mục tiêu: xây dựng mô hình nhận dạng khuôn mặt tự thiết kế (CNN nhỏ, huấn luyện bằng ArcFace) chạy trên Raspberry Pi 3B.
Ràng buộc cứng: không dùng FaceNet, MobileFaceNet hay bất kỳ mô hình nhận dạng pretrained nào; nhận dạng chạy trên thiết bị, không gửi ảnh đi đâu.
Cách làm:
1. Làm đúng thứ tự Giai đoạn 0 → 5. Sau mỗi giai đoạn, chạy kiểm tra của Cổng nghiệm thu tương ứng, báo cáo số liệu thật, rồi DỪNG và chờ tôi xác nhận trước khi sang giai đoạn sau.
2. Bắt đầu bằng Giai đoạn 0: đo tốc độ kiến trúc trên Pi bằng trọng số ngẫu nhiên, chưa huấn luyện.
3. Ghi mọi thí nghiệm (kể cả thất bại) vào EXPERIMENTS.md; cố định seed; không sửa ngưỡng hay tập kiểm thử để số đẹp hơn.
4. Gặp điều SPEC không nói rõ hoặc cần quyết định lớn (bộ phát hiện mặt, dữ liệu, phần cứng) thì hỏi tôi, không tự đoán.
5. Không tải dữ liệu hay thư viện ngoài danh mục cho phép trong SPEC; ghi lại nguồn và giấy phép của mọi dữ liệu.
Bắt đầu: tóm tắt SPEC bằng lời của bạn trong 10 dòng, liệt kê câu hỏi còn mở, rồi chờ tôi trả lời.
```

**Cần xác nhận với khách trước khi giao agent:** (1) bộ phát hiện mặt (YuNet hay Haar/HOG) có được phép không; (2) dùng dữ liệu công khai như CASIA-WebFace có được chấp nhận và giấy phép dữ liệu phù hợp không; (3) phạm vi keypad.
