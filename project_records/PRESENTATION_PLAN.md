# Kế hoạch slide thuyết trình PromptAlign AI

Ngày lập: 01/11/2026. Học phần: Học máy nâng cao; lớp Học máy nâng cao-1-1-26(N01). Giảng viên: Phạm Tiến Lâm.

Thành viên: Nguyễn Như Hoàn — 23010001; Nguyễn Quang Huy — 23010454; Đỗ Văn An — 23010189.

## 1. Mục tiêu và thời lượng

Giả định buổi trình bày có 15 phút báo cáo và 5 phút hỏi đáp; chưa phải thời lượng giảng viên đã xác nhận. Chuẩn bị 15 slide chính, 6 slide dự phòng. Tổng thời gian bảng dưới là 900 giây, đã gồm 2 phút demo.

Thông điệp xuyên suốt: dự án xây dựng được pipeline học có giám sát và ứng dụng chấm mức độ phù hợp ảnh–văn bản; head hồi quy có kết quả tốt hơn các baseline trên split GenAI-Bench đang xét, nhưng tổng quát hóa sang ảnh mới và kiểm tra chi tiết còn hạn chế. BLIP-ITM hỗ trợ xử lý sai nội dung lớn, chưa giải quyết đếm đối tượng.

Buổi trình bày cần trả lời ba câu hỏi: bài toán có ích ở đâu; nhóm đã xử lý dữ liệu, huấn luyện và triển khai như thế nào; bằng chứng nào cho thấy kết quả đạt được và giới hạn còn lại. Không đọc lại toàn bộ báo cáo hoặc dành nhiều thời gian cho thao tác cài đặt.

## 2. Kịch bản 15 slide chính

| Slide | Tiêu đề và thông điệp | Nội dung cần xuất hiện | Hình/bằng chứng | Thời gian | Người trình bày đề xuất |
|---|---|---|---|---:|---|
| 1 | PromptAlign AI — Đánh giá mức độ phù hợp ảnh–văn bản | Tên đề tài, học phần, giảng viên, ba thành viên/MSSV. Mở bằng câu hỏi: ảnh đẹp có đồng nghĩa với đúng prompt? | Logo người dùng cung cấp; tên đề tài rút gọn dễ đọc | 30 giây | Hoàn |
| 2 | Bài toán: ảnh đẹp vẫn có thể sai yêu cầu | Đầu vào ảnh + prompt; đầu ra điểm 1–5 và thứ hạng. Giá trị: hỗ trợ lọc và so sánh kết quả sinh ảnh trước khi con người chọn | Ví dụ ô tô nhưng prompt yêu cầu xe đạp; giữ nguyên prompt | 50 giây | Hoàn |
| 3 | Mục tiêu và phạm vi | Chấm một ảnh; xếp hạng 2–6 ảnh cùng prompt; hiển thị kết quả và metric. Công cụ hỗ trợ quyết định, không chứng nhận ảnh đúng mọi chi tiết | Ba khối chức năng; nêu rõ điểm phù hợp khác chất lượng thẩm mỹ | 40 giây | Hoàn |
| 4 | Dữ liệu và nhãn mục tiêu | GenAI-Bench, 12 shard, 9.598 cặp hợp lệ; mỗi cặp có ba điểm gốc; nhãn hồi quy là trung bình. Loại hai cặp nhãn lỗi, không điền nhãn | Sơ đồ một prompt → nhiều ảnh → ba điểm → nhãn trung bình; bảng QA ngắn từ hồ sơ | 60 giây | Hoàn |
| 5 | Chia tập và kiểm soát rò rỉ | Train/validation/test = 6.718/1.440/1.440 cặp; nhóm theo prompt. Scaler chỉ fit train; validation chọn checkpoint, test gốc dùng sau khóa ứng viên | Sơ đồ chia nhóm, 1.120/240/240 prompt; ghi riêng rằng test đã được dùng lại ở đợt cải tiến sau | 60 giây | Hoàn |
| 6 | Phương pháp: CLIP đóng băng + head hồi quy | CLIP ViT-B/32 tạo hai vector 512 chiều, ghép thành 1.024 chiều → scaler → MLP 1.024→64→1; đầu ra 1+4 sigmoid. Phân biệt CLIP cosine và điểm dự đoán 1–5 | Sơ đồ train/inference, tô riêng khối đóng băng và khối được học; tối đa một công thức | 70 giây | Huy |
| 7 | Huấn luyện và chọn mô hình | Đối chứng Mean, cosine, Ridge, MLP. MLP: MSE, Adam, learning rate 0,001, tối đa 100 epoch, patience 15; seed chính 42, kiểm thêm 43/44. Tốt nhất epoch 20, dừng 35 | learning_curve.pdf; giải thích hai trục train MSE/validation MAE. GPU T4 trích đặc trưng; head trong thực nghiệm gốc fit bằng CPU trên Kaggle | 60 giây | Huy |
| 8 | Các giai đoạn thực hiện và vấn đề đã xử lý | VS Code → GitHub → Kaggle → artifact → web local. Ba ví dụ: xung đột dependency → pin/kiểm môi trường; nhãn lỗi → loại có ghi nhận; nhầm artifact/scaler → kiểm hash và replay CPU | Tiến trình 5 khối cùng ba cặp vấn đề–giải pháp. Đưa log chi tiết sang slide dự phòng | 50 giây | Huy |
| 9 | Tiêu chí đánh giá | MAE/RMSE đo sai số điểm; Spearman đo thứ hạng; pairwise so ảnh cùng prompt. Nêu chiều tốt lên và tập đánh giá | Ví dụ ngắn: dự đoán 4,2 so với nhãn 3,2 có sai số tuyệt đối 1,0. Không gọi MAE là accuracy | 60 giây | Huy |
| 10 | Kết quả trên test gốc | MLP MAE 0,7919; Spearman 0,4371. Mean MAE 0,9257; Ridge 0,9125. MLP tốt hơn các baseline trong thiết lập này, chưa phải mức chính xác tuyệt đối cao | baseline_mae.pdf hoặc biểu đồ test riêng dựng từ tables/test.tex; số liệu ba seed đưa xuống ghi chú/dự phòng | 60 giây | Huy |
| 11 | Ảnh mới bộc lộ giới hạn tổng quát hóa | External20: MLP MAE 1,4565, Spearman −0,3075. Ví dụ sai đối tượng vẫn điểm cao; giải thích vì sao cần thử cải tiến. Tập nhỏ, đã dùng trong phát triển nên không còn là tập xác nhận độc lập | Một ca lỗi và hai metric lớn; ghi nguồn nhãn/phạm vi, không dùng nhãn v2 mô phỏng làm nhãn người | 65 giây | Huy |
| 12 | BLIP-ITM: cải thiện một số hành vi, có đánh đổi | Công thức gate: 1+(điểm MLP−1)×sqrt(p_ITM). Bảng đợt PR: MAE 0,791966→0,790387; RMSE 0,966937→0,977287; Spearman 0,436959→0,471556. Chưa có bằng chứng ý nghĩa thống kê | Bảng ba dòng, mũi tên tăng/giảm rõ ràng. Ghi head PR khác head web, test này đã từng được sử dụng | 55 giây | An |
| 13 | Demo ứng dụng | Chấm ảnh táo; ảnh ô tô với prompt xe đạp; xếp hạng hai ảnh cùng prompt nếu đã rehearsal thành công. Chỉ rõ prompt, điểm và phiên bản mô hình | Web chạy thật, có ảnh toàn trang dự phòng. Dành 120 giây cho cả thao tác và giải thích | 120 giây | An |
| 14 | Ca chưa giải quyết: số lượng và chi tiết | Ảnh hai quả cam nhưng prompt yêu cầu ba quả vẫn đạt khoảng 3,7841. Không dùng p_ITM như xác suất đúng mọi ràng buộc. Giới hạn ngôn ngữ/prompt và tập ngoài nhỏ | web_count_full.png, nguyên trang; chú thích lớn ghi “2 quả trong ảnh / yêu cầu 3 quả / điểm vẫn cao” | 60 giây | An |
| 15 | Kết luận và hướng phát triển | Đã có pipeline từ QA đến web, mô hình học trên đặc trưng đóng băng và bằng chứng thực nghiệm. Ưu tiên tiếp: tập xác nhận mới, nhãn người chấm độc lập, kiểm số lượng/quan hệ, hiệu chỉnh điểm | Ba kết quả đạt được, ba hướng tiếp theo; giữ slide này trong phần hỏi đáp | 60 giây | An |

Phân công trên chỉ dành cho trình bày, không thay thế xác nhận đóng góp thực tế. Hoàn: 4 phút; Huy: 6 phút 05 giây; An: 4 phút 55 giây. Nếu cần chia thời gian gần bằng nhau, chuyển slide 8 sang Hoàn và đổi người ở ranh giới slide; không sửa thứ tự khoa học chỉ để chia đều số slide.

## 3. Kịch bản demo và phương án dự phòng

Trước buổi thuyết trình, khởi động đúng source/checkpoint đang được dùng, đợi CLIP và BLIP load xong, kiểm health và thử một yêu cầu để làm nóng. Ghi model_version thực tế vào ghi chú demo; không suy ra trạng thái server từ lần chạy trước. Không cài dependency hoặc tải checkpoint trên sân khấu.

| Mốc trong 120 giây | Thao tác | Điều cần nói |
|---|---|---|
| 0–30 | Chọn ảnh táo và prompt “A red apple on a white plate.”, chấm điểm | Giải thích đầu vào và thang điểm; bằng chứng trước ghi khoảng 4,07, không hardcode số vào lời nói nếu bản chạy khác |
| 30–65 | Chọn ảnh ô tô, prompt “A red bicycle parked in front of a white house.” | Điểm web có gate trước đây khoảng 1,26, baseline khoảng 4,66 ở kiểm tra trước. Không gọi đây là đối chứng live nếu không chạy hai model |
| 65–105 | So sánh hai ảnh cùng prompt, khi đã kiểm trước | Giải thích xếp hạng tương đối trong nhóm; đọc kết quả thực, không định trước ảnh thắng |
| 105–120 | Chốt luồng và chuyển slide 14 | Hệ thống chạy được nhưng còn lỗi chi tiết; dẫn sang ví dụ hai/ba quả cam |

Nếu một yêu cầu chờ quá khoảng 10 giây hoặc gặp lỗi, chuyển ngay sang ảnh/video dự phòng, nói rõ đó là kết quả ghi trước. Không gọi ảnh tĩnh là demo đang chạy. Nếu chưa chuẩn bị được ca so sánh ổn định, dùng toàn bộ thời gian cho hai ca chấm ảnh; không ứng biến bằng ảnh chưa kiểm.

Ảnh dự phòng hiện có tại `academic_report/figures/web_apple_full.png`, `web_mismatch_full.png`, `web_count_full.png`, kèm `capture_evidence.json`. Ca so sánh nhiều ảnh và video demo: **chưa chuẩn bị trong nhiệm vụ lập kế hoạch này**. Khi dựng slide, cần chụp mới luồng so sánh nguyên trang và ghi model_version/API thật.

## 4. Sáu slide dự phòng cho hỏi đáp

| Mã | Nội dung | Câu hỏi phục vụ |
|---|---|---|
| A1 | CLIP contrastive pretraining, hai encoder đóng băng; kiến trúc head và scaler | Nhóm thực sự train phần nào? Có fine-tune CLIP không? |
| A2 | Nhãn, hai cặp bị loại, prompt gần trùng cùng train, group split | Chia dữ liệu có rò rỉ không? Nhãn đáng tin đến đâu? |
| A3 | Bảng metric đầy đủ, ba seed và epoch tốt nhất | Mô hình ổn định không? Vì sao chọn seed 42? |
| A4 | Interaction/hybrid/weak negatives/ensemble và kết quả không đạt kỳ vọng | Đã thử cải tiến gì? Vì sao không dùng ensemble trên web? |
| A5 | Kiến trúc FastAPI–React, kiểm checkpoint/scaler; kiểm thử thật kèm ngày và phạm vi | Backend/frontend hoạt động ra sao? Có kết quả kiểm thử nào? |
| A6 | Tài liệu tham khảo chính, nguồn dataset và sơ đồ các đợt đánh giá | Nguồn học thuật? Kết quả nào thuộc head gốc, PR, web? |

Chuẩn bị câu trả lời ngắn: GPU chủ yếu tăng khả năng/tốc độ tính toán, không tự sửa sai ngữ nghĩa; điểm 4/5 không phải xác suất đúng 80%; cosine không phải điểm người chấm; đã dùng lại test nên cần tập xác nhận mới; kiểm thử phần mềm đạt không đồng nghĩa chất lượng mô hình đã nghiệm thu mọi trường hợp.

## 5. Quy cách hình ảnh và trình bày

Dùng khổ 16:9, nền sáng, màu xanh đậm và cam từ logo. Tiêu đề khoảng 30–36 pt, nội dung 22–26 pt, nguồn tối thiểu 14 pt và kiểm thực tế khi trình chiếu. Mỗi slide một thông điệp, tối đa khoảng ba ý chính; phần giải thích chi tiết đặt ở ghi chú người nói.

Không chép nguyên đoạn báo cáo, ảnh bảng LaTeX hoặc log dài lên slide. Vẽ lại sơ đồ bằng vector và biểu đồ từ số liệu lưu sẵn; mỗi bảng chỉ giữ các cột đang giải thích. Công thức chính chỉ cần đầu ra MLP và gate; công thức metric đầy đủ để dự phòng.

Ảnh minh chứng giữ toàn trang, không cắt riêng card điểm. Dành một slide cho một ảnh; đặt chú thích tóm tắt bên cạnh, không sửa số liệu bên trong ảnh. Khi toàn trang bị thu nhỏ khó đọc, ưu tiên mở ảnh gốc hoặc demo web; có thể chụp lại toàn bộ giao diện ở viewport phù hợp máy chiếu, giữ prompt, ảnh, kết quả và cảnh báo.

Ghi ngắn tên nguồn và phạm vi dưới mỗi kết quả: dataset/split, mô hình, đợt đánh giá. Màu sắc phải phân biệt dữ liệu gốc, thử nghiệm cải tiến và ca minh họa. Không dùng tiêu đề “độ chính xác 99,86%” cho phép thử tráo prompt 1.438/1.440 vì đó không phải accuracy chung của hệ thống.

## 6. Nguồn để dựng slide

| Nội dung | Tệp trong project_records/ |
|---|---|
| Bìa, danh tính, giảng viên | academic_report/metadata.tex; academic_report/logo.png |
| Phương pháp và cấu hình | academic_report/chapters/02_background.tex; 03_method.tex |
| Quá trình triển khai | REPORT_REVISION_PLAN.md; docs/PROGRESS.md; academic_report/chapters/04_system.tex |
| Baseline và seed | academic_report/tables/test.tex; validation.tex; seeds.tex |
| Gate và phân tích giới hạn | academic_report/tables/gate.tex; chapters/05_results.tex |
| Đồ thị | academic_report/figures/baseline_mae.pdf; learning_curve.pdf |
| Ảnh minh chứng toàn trang | academic_report/figures/web_apple_full.png; web_mismatch_full.png; web_count_full.png |
| Truy xuất số liệu | academic_report/evidence/sources.json và các artifact được liệt kê |
| Kiểm thử phiên bản merge | reports/results/G7_merged_run_20261031.md |
| Tài liệu tham khảo | academic_report/references.bib; SOURCES_VERIFIED.md |

## 7. Các bước thực hiện và điều kiện hoàn thành

1. Chốt thời lượng thực tế; nếu chưa có thông báo, dùng bản 15 phút này. Không cần huấn luyện hay mở lại test để dựng slide.
2. Dựng 15 slide chính và 6 slide dự phòng; viết ghi chú 3–5 câu/slide, đối chiếu metric với tệp nguồn. Có thể dùng Beamer để đồng bộ LaTeX/Overleaf của báo cáo; xuất PDF để trình chiếu ổn định.
3. Chuẩn bị riêng ca so sánh nhiều ảnh; kiểm web thực tế, chụp toàn trang, ghi bằng chứng và quay demo ngắn nếu có công cụ phù hợp.
4. Chạy thử toàn bộ bài, bấm giờ 15 phút gồm demo và chuyển người. Lần đầu cắt ý thừa, lần hai kiểm số liệu và chuyển cảnh; không tăng tốc đọc để bù slide quá dày.
5. Xuất PDF, kiểm từng trang trên màn hình 16:9, font tiếng Việt, hình không cắt, nguồn đọc được. Giữ PDF, ảnh/video dự phòng và dữ liệu demo trên máy local.

Nghiệm thu slide khi: tổng thời gian rehearsal không quá thời lượng được giao; số liệu có nguồn và đúng mô hình/split; mỗi người giải thích được phần mình; demo có đường lui; không còn thông tin bìa giữ chỗ; các ca lỗi vẫn được trình bày. Hiện trạng: **kế hoạch đã lập; file slide, video và rehearsal chưa thực hiện**.

## 8. Nếu chỉ được 10 phút

Gộp slide 2–3 và 4–5; đưa slide 8 và chi tiết seed sang dự phòng; giải thích metric trong 30 giây; chỉ demo hai ca trong 60 giây. Giữ kết quả test, external20, BLIP có đánh đổi và ca lỗi đếm. Không bỏ phần hạn chế để dành chỗ cho thêm tính năng giao diện. Nếu được 20 phút, mở rộng quá trình xử lý lỗi và hỏi đáp phương pháp thay vì thêm nhiều slide lý thuyết chung.
