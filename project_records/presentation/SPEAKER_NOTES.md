# Ghi chú thuyết trình

15 slide chính, khoảng 15 phút gồm demo; slide 16–21 để hỏi đáp, slide 22 là ảnh demo dự phòng. Phân công nói chỉ là đề xuất, không phải xác nhận đóng góp. Không đọc nguyên văn ghi chú.

1. **Hoàn · 30 giây.** Giới thiệu nhóm và đề tài. Mở bằng câu hỏi “Ảnh đẹp có đồng nghĩa với đúng yêu cầu?”. Giới thiệu trình tự: dữ liệu, mô hình, kết quả, ứng dụng và hạn chế.
2. **Hoàn · 50 giây.** Prompt yêu cầu xe đạp đỏ nhưng ảnh là ô tô. Màu và nền đúng vẫn không đủ. Giá trị ứng dụng là hỗ trợ lọc kết quả sinh ảnh; điểm phù hợp không đồng nhất với điểm thẩm mỹ.
3. **Hoàn · 40 giây.** Nêu ba đầu ra: chấm một ảnh, so sánh 2–6 ảnh và đối chiếu kết quả. Giải thích xếp hạng chỉ trong nhóm ảnh cùng prompt. Không giới thiệu hệ thống như chatbot tự do hoặc công cụ sinh ảnh.
4. **Hoàn · 60 giây.** Nhãn là trung bình ba điểm gốc, không do nhóm tự gán lại. Dữ liệu còn 9.598 cặp sau loại hai cặp lỗi. QA được thực hiện trước thực nghiệm đầy đủ; không sửa nhãn để cải thiện metric.
5. **Hoàn · 60 giây.** Chia theo nhóm prompt để tránh các ảnh liên quan bị rải sang nhiều tập. Scaler chỉ fit train. Test gốc được mở sau khi khóa ứng viên; các đợt cải tiến sau đã xem lại test, cần nói rõ nếu được hỏi.
6. **Huy · 70 giây.** CLIP chuyển ảnh và văn bản thành hai vector 512 chiều. Ghép 1.024 chiều, chuẩn hóa và học head hồi quy nhỏ. Nhóm train head; CLIP không được fine-tune. Sigmoid giới hạn đầu ra trong khoảng 1–5.
7. **Huy · 60 giây.** So sánh Mean, cosine, Ridge và MLP. Chọn checkpoint bằng validation, epoch tốt nhất 20 thay vì epoch cuối 35. Hai đường có metric/trục khác nhau, không so độ cao trực tiếp. T4 trích embeddings; head gốc fit CPU trên Kaggle.
8. **Huy · 50 giây.** Giải thích code được phát triển local, đồng bộ GitHub, Kaggle thực hiện tính toán và xuất artifact về web. Tập trung ba bài học: pin môi trường, QA nhãn, giữ scaler/checkpoint nhất quán. Đây là quy trình có kiểm tra chứ không chỉ chạy notebook một lần.
9. **Huy · 60 giây.** MAE dễ diễn giải theo đơn vị điểm; RMSE nhạy với lỗi lớn. Spearman và pairwise bổ sung góc nhìn thứ hạng. Nêu ví dụ sai số 1 điểm, tránh gọi MAE là accuracy.
10. **Huy · 60 giây.** Chỉ vào cột test của MLP và đối chứng. MAE 0,7919 thấp hơn Mean/Ridge trong cùng protocol. Spearman 0,4371 cho thấy thứ hạng còn chưa mạnh; không chuyển thành phần trăm chính xác.
11. **Huy · 65 giây.** Kết quả ngoài kém hơn: MAE 1,4565, tương quan âm. Sai đối tượng vẫn điểm cao là lý do khảo sát cải tiến. External20 nhỏ và đã được dùng trong phát triển, không phải kiểm chứng tổng quát độc lập.
12. **An · 55 giây.** BLIP-ITM thêm tín hiệu khớp ảnh–văn bản; gate giảm điểm khi ITM thấp. MAE giảm rất ít, RMSE lại tăng, Spearman tăng. Bảng này dùng head local đợt PR, khác head web; chưa có kiểm định ý nghĩa thống kê.
13. **An · 120 giây.** Mở web đã khởi động/làm nóng trước. Chấm táo, rồi ô tô với prompt xe đạp; chỉ chạy so sánh nhiều ảnh nếu đã rehearsal. Khi chờ quá khoảng 10 giây hoặc lỗi, dùng slide 22 và nói rõ kết quả ghi trước. Ảnh slide là bằng chứng lịch sử, không giả thành thao tác live.
14. **An · 60 giây.** Chỉ ra ảnh có hai quả trong khi prompt yêu cầu ba. Điểm khoảng 3,78 vẫn cao. Khớp nội dung tổng thể chưa đủ cho đếm/quan hệ; không diễn giải ITM thành xác suất đúng mọi chi tiết.
15. **An · 60 giây.** Chốt ba kết quả và ba ưu tiên tiếp theo. Nhấn mạnh vai trò hỗ trợ sàng lọc. Giữ slide này khi mời câu hỏi; chỉ mở phần dự phòng khi cần.

## Kiểm tra trước buổi trình bày

- Mở PDF toàn màn hình 16:9; kiểm khả năng đọc từ xa, nhất là bảng và nguồn.
- Kiểm đúng backend/checkpoint đang phục vụ; ảnh lịch sử dùng head gốc + BLIP-ITM.
- Chuẩn bị ảnh và prompt sẵn trên máy; không tải model hoặc cài dependency trên sân khấu.
- Tập chuyển người và demo có bấm giờ; 15 phút là dự kiến, chưa có kết quả rehearsal.
- Nếu chỉ có 10 phút: gộp bài toán/phạm vi, dữ liệu/split; đưa tiến trình xử lý lỗi xuống dự phòng; demo hai ca trong 60 giây. Giữ kết quả ngoài và hạn chế.

## Câu hỏi thường gặp

**GPU có làm điểm đúng hơn không?** GPU thay tài nguyên tính toán, không tự sửa dữ liệu, mục tiêu học hoặc khả năng suy luận.

**Đã train chưa?** Có, Ridge/MLP học trên đặc trưng GenAI-Bench. CLIP và BLIP dùng pretrained, không train từ đầu.

**Vì sao không gọi 4/5 là đúng 80%?** Đây là đầu ra hồi quy theo thang nhãn người chấm, không phải xác suất được hiệu chỉnh.

**Vì sao không dùng seed tốt nhất?** Seed chính 42 định trước; seed 43/44 khảo sát ổn định. Tránh chọn seed chỉ vì quan sát kết quả tốt hơn.

**Có thể tự động nghiệm thu ảnh không?** Chưa: lỗi đếm và thay chi tiết vẫn tồn tại, tập xác nhận mới còn cần bổ sung.
