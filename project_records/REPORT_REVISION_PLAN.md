# Kế hoạch chỉnh sửa báo cáo theo bài mẫu

Ngày lập: 31/10/2026. Nguồn tham khảo cấu trúc: báo_cáo.zip do người dùng cung cấp, chứa thư mục final_report/. Phạm vi: tham khảo cách tổ chức nội dung; không sao chép kết quả, tác giả, phân công hoặc khẳng định thực nghiệm của bài mẫu.

Kế hoạch này điều chỉnh REPORT_PLAN.md và dùng cho vòng biên tập tiếp theo. Phần sửa lỗi biên dịch, thay ảnh toàn trang và bỏ mô tả công cụ hỗ trợ soạn thảo được thực hiện ngay. Việc tái cấu trúc toàn bộ chương được theo dõi riêng, không coi là đã xong chỉ vì có kế hoạch.

## 1. Nhận xét về bài mẫu và báo cáo hiện tại

Bài mẫu gồm Mở đầu → Tổng quan tài liệu → Cơ sở lý thuyết → Cài đặt hệ thống và thực nghiệm → Kết quả và phân tích → Kết luận. Phần cài đặt giải thích môi trường, dữ liệu, hạ tầng mã nguồn, tham số và quy trình. Phần kết quả đi từ bảng so sánh đến phân tích, đường học, chi phí và giới hạn.

Báo cáo hiện tại đã có số liệu và công thức nhưng gộp tổng quan với lý thuyết; nội dung phương pháp, diễn biến triển khai và kết quả chưa kết nối đủ rõ. Cần bổ sung quá trình ra quyết định, các lỗi thật đã gặp và bằng chứng sau xử lý. Một số thông tin quản trị như clone/commit nên đưa vào phụ lục thay vì lặp nhiều trong nội dung chính.

Không áp dụng máy móc mọi chi tiết của bài mẫu: không chép cấu hình GPU, dataset hoặc cách theo dõi test của bài khác. Không dùng tùy chọn 13pt của report tiêu chuẩn vì không hỗ trợ như mong muốn; giữ 12pt theo writing_guidelines.md. Không đưa kết luận “tái lập chính xác” chỉ từ chênh metric nhỏ.

## 2. Cấu trúc sáu chương sau chỉnh sửa

| Chương | Nội dung mới | Thao tác với bản hiện tại |
|---|---|---|
| 1. Mở đầu | Bối cảnh, mục tiêu, phạm vi, đóng góp và bố cục | Giữ nội dung cốt lõi chương 1, giảm câu dẫn chung chung |
| 2. Tổng quan tài liệu | Các hướng chấm ảnh–văn bản; CLIPScore, hồi quy, ITM, VQA; lý do chọn hướng | Tách phần công trình liên quan từ chương 2; so sánh có tiêu chí, không chỉ kể tên |
| 3. Cơ sở lý thuyết và phương pháp | Phát biểu bài toán, CLIP, đặc trưng, scaler, Ridge, MLP, loss, gate, metric | Gom công thức từ chương 2–3; giải thích ký hiệu và vai trò từng khối |
| 4. Các giai đoạn thực hiện và triển khai hệ thống | Môi trường → dữ liệu → embeddings → huấn luyện → tích hợp → đánh giá lỗi và cải tiến | Trọng tâm bổ sung; ghép phần thực hành chương 3–4 thành tiến trình có bằng chứng |
| 5. Kết quả thực nghiệm và phân tích | Baseline, ba seed, test gốc, ảnh ngoài, các cải tiến, web và hiệu năng | Giữ kết quả thật, thêm phân tích nguyên nhân/đánh đổi; tránh lặp bảng ở chương 4 |
| 6. Kết luận và hướng phát triển | Mức đáp ứng mục tiêu, hạn chế, bước tiếp theo | Kết luận theo bằng chứng, không hứa hoặc tuyên bố hoàn thành phần chưa chạy |

Phần đầu giữ bìa, tóm tắt, bảng phân công, mục lục, danh mục hình/bảng/thuật ngữ. Không tự điền tên, MSSV hoặc đóng góp chưa xác nhận. Phụ lục chứa revision/checksum, nguồn artifact, rubric và hướng dẫn tái lập.

## 3. Nội dung chi tiết chương các giai đoạn thực hiện

Mỗi giai đoạn viết bằng đoạn văn nối tiếp: mục tiêu và đầu vào; cách làm; vấn đề quan sát được; cách giải quyết; kết quả kiểm tra và giới hạn. Không biến thành nhật ký mọi lệnh hoặc lặp năm nhãn cứng ở tất cả đoạn.

| Giai đoạn | Quá trình và kỹ thuật cần giải thích | Vấn đề và hướng xử lý có bằng chứng | Kết quả cần đưa vào |
|---|---|---|---|
| 4.1. Chuẩn bị môi trường và luồng làm việc | VS Code, GitHub, Kaggle; pin dependency; script và notebook điều phối; smoke test | Lỗi import/bootstrap, tương thích thư viện; kiểm môi trường sạch trước chạy dữ liệu đầy đủ | Log môi trường/QA hiện có; không gọi CPU head là GPU training |
| 4.2. Chuẩn bị dữ liệu | Đọc 12 shard, khóa cặp tổng hợp, giải mã ảnh, kiểm 3 nhãn, mean/std, manifest | Hai cặp nhãn lỗi; prompt gần trùng; chia nhóm tránh leakage | 9.598 cặp, 6.718/1.440/1.440; lý do loại/giữ, không tự sửa nhãn |
| 4.3. Trích đặc trưng | CLIP frozen, RGB/tokenization, batch, inference mode, chuẩn hóa L2, lưu khóa và vectors | Bộ nhớ, thứ tự mẫu, NaN/Inf, giới hạn token | Embeddings đúng shape/hash, thời gian trích thật; không đoán batch size |
| 4.4. Huấn luyện head | Scaler chỉ train, mean/Ridge/MLP, Adam full-batch, early stopping, ba seed | Overfit, chọn epoch cuối, nhầm scaler/checkpoint, chênh CPU/GPU | Seed chính 42, best epoch 20, dừng 35, CPU replay; hình đường học |
| 4.5. Nhận artifact và tích hợp | ZIP/CRC/hash, loader, FastAPI, React, session và API | Link Output 404 do nhầm đường dẫn filesystem/URL; encoding subprocess Windows | Cách lấy Output đúng; test liên quan đạt; giao diện với checkpoint thật |
| 4.6. Phân tích lỗi và thử cải tiến | External20, đổi prompt, interaction/hybrid, weak negatives, ensemble, BLIP | Điểm cao dù sai đối tượng; dao động seed; v2 là nhãn mô phỏng; lỗi đếm | Giữ kết quả không cải thiện, phân biệt thử nghiệm phát triển và kiểm chứng độc lập |
| 4.7. Kiểm thử và chuẩn bị demo | Unit/integration/browser; phiên bản mô hình; đo CPU | Chạy được chưa đồng nghĩa chấm đúng; benchmark baseline không áp cho gate | Bảng kiểm thử gọn, ảnh toàn trang, ca thành công và ca lỗi |

G6 trong kế hoạch gốc là phần mở rộng tùy chọn; không trình bày mọi mục G0–G7 đều đã nghiệm thu. Dùng tên giai đoạn dễ đọc trong báo cáo; mã G0–G7 chỉ đặt trong bảng đối chiếu/phụ lục nếu cần.

## 4. Bổ sung phân tích kết quả

Mỗi bảng cần đoạn giải thích trước và phân tích sau. Phân tích phải nêu metric nào cải thiện, metric nào xấu đi, mức thay đổi, điều kiện so sánh và giới hạn suy luận.

- Baseline: giải thích vì sao Mean không phân biệt thứ hạng, cosine không có MAE và MLP tốt hơn trên split đang xét.
- Đường học: phân biệt MSE trước bước cập nhật và MAE sau bước cập nhật; giải thích early stopping.
- Ảnh ngoài: phân tích sai đối tượng, số lượng và trạng thái; không che kết quả Spearman âm.
- Mở rộng đặc trưng: trình bày các cấu hình thất bại và lý do chưa thay mô hình chỉ vì một seed tốt.
- Gate: so trong cùng đợt, chỉ rõ MAE giảm rất ít, RMSE tăng; tách head local với head web.
- Hiệu năng: báo thiết bị, batch, cách đo; không trộn benchmark và thời gian một yêu cầu.
- Giới hạn: dữ liệu ngoài ít, nguồn nhãn, lịch sử dùng lại test; không tuyên bố ý nghĩa thống kê chưa kiểm.

## 5. Kế hoạch hình minh chứng

| Hình | Yêu cầu | Nguồn |
|---|---|---|
| Sơ đồ tổng thể | Vector, đầy đủ train và inference, chỉ rõ phần được học | TikZ từ kiến trúc thật |
| Môi trường và QA | Nếu có ảnh gốc thì dùng toàn ảnh; nếu chỉ có log, trình bày log hoặc bảng với nguồn rõ | Artifact G0/G1; không dựng lại màn hình Kaggle rồi gọi là ảnh chụp lịch sử |
| Embeddings/training | Cấu hình và kết quả từ log; đồ thị vector nguyên vẹn | G3 review và lịch sử epoch |
| Giao diện chấm ảnh | Chụp toàn trang, giữ prompt, ảnh, điểm và phiên bản; trang riêng nếu cần | Playwright, không crop card |
| So sánh nhiều ảnh | Toàn luồng kết quả, không chỉ chụp cột điểm | Chụp mới khi viết phần triển khai |
| Ca mismatch và lỗi đếm | Toàn trang cho cả ca tốt và ca sai; caption nói rõ dữ liệu/model | Ảnh đầy đủ đã có hoặc chụp mới |
| Bảng kiểm thử | Từ log thật, phân biệt PASS/SKIP và phạm vi | Hồ sơ pytest/E2E; không tạo màn hình test giả |

Ảnh toàn trang đặt trên trang hình riêng nếu chữ bị thu nhỏ, không cắt nhỏ để nhét vào đoạn. Giữ tệp nguyên bản và JSON API. Chỉ đổi tỉ lệ hiển thị theo trang, không sửa nội dung ảnh hoặc bỏ phần cảnh báo.

## 6. Văn phong và nội dung cần bỏ

Bỏ đoạn giải thích cụ thể công cụ hỗ trợ đã soạn LaTeX/tổng hợp/dựng hình như thế nào. Không tự thêm tuyên bố về tác giả hoặc quy trình thực hiện không có bằng chứng.

Giữ thông tin có ý nghĩa khoa học về mô hình, dữ liệu ảnh sinh và nguồn nhãn mô phỏng. Không đổi nhãn mô phỏng thành nhãn ba người chấm. Phần thân dùng văn phong học thuật, tránh lặp câu cảnh báo ở mọi mục; gom giới hạn về phần thảo luận và ghi chú bảng thích hợp.

## 7. Sửa LaTeX và quy trình kiểm tra trước bàn giao

Ảnh lỗi người dùng gửi chỉ ra Misplaced noalign tại bottomrule trong chương kết quả. Kiểm tra các bảng được sinh từ file con; sửa cách chèn bảng để toàn bộ tabular nằm trong cùng file và input được gọi ngoài alignment. Không chỉ thêm dấu xuống dòng tùy tiện rồi bỏ qua lỗi sau đó.

| Thứ tự | Công việc | Điều kiện đạt |
|---|---|---|
| P0 | Lưu nguyên trạng ZIP cũ để đối chiếu; tái hiện/sửa lỗi bảng | Không còn Misplaced noalign, Missing brace/endgroup/cr |
| P1 | Thay ảnh trích vùng bằng ảnh đầy đủ, bỏ mô tả công cụ hỗ trợ soạn | Mọi ảnh còn prompt/ảnh/điểm; nguồn dữ liệu vẫn trung thực |
| P2 | Tách chương tổng quan và lý thuyết, tổ chức lại chương triển khai | Ngay sau lý thuyết là các giai đoạn thực hiện có vấn đề–giải pháp–kết quả |
| P3 | Bổ sung minh chứng, phân tích và lời dẫn | Mỗi hình/bảng có tham chiếu, nguồn và phân tích |
| P4 | Biên dịch thật và kiểm PDF | Không lỗi LaTeX, không citation/ref thiếu, có toàn bộ chương và tài liệu tham khảo |
| P5 | Xem bố cục, đóng ZIP rồi biên dịch lại từ ZIP giải nén | Không phụ thuộc file ngoài; ảnh/bảng không tràn; PDF có kết luận/phụ lục |

Kiểm tra tĩnh không đủ nghiệm thu biên dịch. Nếu môi trường chưa biên dịch được, phải ghi rõ BLOCKED thay vì gửi gói với lời khẳng định đã chạy. Cảnh báo underfull/overfull cần xem trang liên quan; không suy ra mất nội dung chỉ từ warning.

## 8. Sản phẩm bàn giao

Kế hoạch này là bản điều chỉnh nội dung. Bản sửa kỹ thuật trước mắt cung cấp ZIP và PDF khi đã biên dịch thành công, kèm biên bản kiểm tra. Vòng biên tập toàn diện tiếp theo hoàn thiện cấu trúc sáu chương ở mục 2, ảnh so sánh nhiều ảnh và phân tích bổ sung. Không chạy lại training hoặc holdout chỉ để viết báo cáo.
