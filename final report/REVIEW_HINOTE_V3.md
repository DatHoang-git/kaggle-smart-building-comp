# Review độc lập bản thảo HVAC v3

Ghi chú cho nhóm tác giả, không đưa vào bản nộp. Các liên kết dẫn đến bản Markdown trong vault dự án. Bản thảo giữ highlight để review. Nội dung comment vẫn nằm trong HiNote.

## Nhận định chính

Điểm mạnh của bài là chỉ ra **quyết định nào làm giảm loss trong từng điều kiện**. Người đọc có thể nhầm mức giảm 5,50% là hiệu quả của riêng ba module, hoặc xem nó như bằng chứng tổng quát hóa sang khí hậu mới. Cả hai cách hiểu đều vượt quá dữ liệu. Full bao gồm các điều chỉnh vận hành. Các tòa nhà được sinh mới nhưng dùng lại chuỗi thời tiết, và nhóm đã xem kết quả trước khi chốt cấu hình.

## Đối chiếu góp ý

| Mục | Phán quyết | Lý do và cách xử lý |
| :--- | :--- | :--- |
| [Introduction](markdown_source/01_introduction.md) | Sửa cách lập luận, giữ một kết quả định lượng | Hai văn phòng cùng nhiệt độ dẫn đến hai quyết định khác nhau. Nêu rõ lưu lượng gió, công suất gia nhiệt, nhiệt tích trong tường và hai bộ hằng số theo thời tiết. Dùng “our controller”, bỏ tính từ tự đánh giá. Giữ một mức giảm gắn với nguồn của 12 tòa nhà. |
| [Related Work](markdown_source/02_related_work.md) | Đồng ý mở rộng baseline | Tách quy tắc điều khiển và quy gán phòng kế thừa từ [10] khỏi phần mới. Đối chứng [12] vẫn ước lượng nhiệt online. Chỉ các hằng số của nó được tối ưu trước. |
| [Problem Formulation](markdown_source/03_problem_formulation.md) | Định nghĩa bằng điều kiện thực nghiệm | Zero-shot cho phép metadata và học trong episode. Không có lượt hiệu chỉnh trước trên tòa nhà đích. |
| [Method](markdown_source/04_method.md) | Đồng ý giải thích RLS, giữ nhóm điều chỉnh vận hành | Phương trình cân bằng cho phép hồi quy độ thay đổi nhiệt độ theo năm hệ số. Ban đêm không thể học hiệu quả coil từ tín hiệu coil bằng 0. Bỏ nhóm điều chỉnh sẽ làm mất mốc so sánh trước khi thêm scheduler. |
| [Setup](markdown_source/05_experimental_setup.md) | Chuyển tên cấu hình đến bảng, giữ thiết kế ghép cặp ở Setup | Cần biết nguồn tòa nhà, thời tiết, seed và cách chọn cấu hình trước khi đọc kết quả. Hai chỉ số sensing cùng dùng phần trăm nhưng trả lời hai câu hỏi khác nhau. |
| [Results](markdown_source/06_results.md) | Giữ diễn giải cạnh bằng chứng | Mỗi mục phải trả lời câu hỏi đặt ra. Giải thích vì sao thứ hạng đảo, vì sao lợi ích tập trung ở vùng lạnh và vì sao recall cao hơn chưa chắc giảm loss. Giả thuyết về nhu cầu chung của AHU chưa được kiểm chứng trực tiếp. |

## Ba phản ví dụ cần giữ khi rút bài

1. **Xếp hạng phụ thuộc phép tổng hợp.** CMA-ES thắng 7/12 tòa nhưng mean loss tăng 0,49%. Chưa thể suy rộng thành kết luận rằng tối ưu offline luôn thất bại.
2. **Thắng nhiều tòa và giảm loss nhiều là hai kết quả khác nhau.** Riêng C3 thắng 9/12 khi so với Intermediate. Bốn tòa ở Fairbanks và Minneapolis chiếm 88,2% mức giảm ròng. Khi loại bốn tòa này, mức giảm còn 1,12%. Đây là phân tích mô tả sau khi xem dữ liệu.
3. **Không có báo sai vẫn có thể là thất bại.** Ở Minneapolis, detector một trạng thái không nhả phòng nào. Precision không xác định. Đây là detector dùng một thành phần của Early BMA, khác shadow observer độc lập trong bản cuối.

## Vì sao chỉ giữ ba phụ lục ngắn

- [A](markdown_source/10_appendix_a.md) cho phép dựng lại các cặp tòa nhà và thời tiết, kiểm tra mẫu số, phạm vi chọn cấu hình và cách tính chênh lệch.
- [B](markdown_source/11_appendix_b.md) giữ các phép cập nhật mà chỉ đọc phương trình thân bài có thể cài đặt khác. Notebook v3 tại revision đã ghi là nguồn đối chiếu cho hằng số và điều kiện biên.
- [C](markdown_source/12_appendix_c.md) cho phép kiểm tra đóng góp từng thành phần loss, mức tập trung lợi ích và các trường hợp chỉ số trung gian đánh lừa người đọc.

Loại khỏi bản nộp lịch sử nhánh cũ, danh sách 19 thử nghiệm, bảng 23 hằng số của đối thủ, log kiểm thử, bảng xếp hạng lặp và manifest dài. Chúng hữu ích để truy nguyên quá trình nghiên cứu nhưng không cần thiết cho lập luận chính. Dữ liệu thực nghiệm trong repo vẫn được giữ nguyên.

## Các việc nên làm nếu muốn nâng mức kết luận

| Ưu tiên | Câu hỏi chưa được trả lời | Kiểm tra có giá trị nhất |
| :--- | :--- | :--- |
| 1 | Lợi ích còn giữ khi đổi cả tòa nhà và thời tiết? | Khóa v3 trước khi chọn bộ kiểm tra mới, đánh giá cùng baseline và cùng seed. Định trước cách báo cáo hai cách lấy trung bình. |
| 2 | Trộn mô hình có dự báo tốt hơn thật không? | Chốt trọng số trước khi nhận nhiệt độ tiếp theo. So sánh dự báo thành phần, trọng số đều và trọng số online trên cùng chuỗi hành động. |
| 3 | Khi nào nhả đúng phòng mới tiết kiệm được năng lượng? | Đếm lệnh thay đổi ở cấp phòng và AHU sau khi nhả. Để kết luận tác động lên loss, chạy cặp có và không nhả với cùng điều kiện ban đầu. |

**Trước khi dàn trang.** Figure 3a có nhãn “−44% drift cut” dễ gợi ý gating là nguyên nhân duy nhất. Nên đổi thành “−44% small-zone RMSE” khi chỉnh hình. Nguồn ghi điểm leaderboard là hồ sơ nộp bài của nhóm. Chưa có bản xuất leaderboard để xác minh độc lập. Trong [danh mục notebook](../notebook/KAGGLE_EXPERIMENT_LINKS.md), dòng Stress-6 cần ghi rõ thắng 5/6 so với [10], 6/6 so với [12]. Không dùng kết quả v4 để thay cho v3.
