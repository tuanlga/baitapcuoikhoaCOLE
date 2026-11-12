---
name: product-consulting
description: Tư vấn sản phẩm bằng cách tra cứu thông tin, giá bán và tình trạng tồn kho.
---

# Product Consulting Skill

## When to use

Sử dụng Skill khi người dùng yêu cầu:
- Tư vấn hoặc đánh giá một sản phẩm.
- Kiểm tra giá và tồn kho trước khi mua.
- Xác định một sản phẩm có sẵn để bán hay không.

## Instructions

Thực hiện lần lượt:

1. Xác định mã sản phẩm từ yêu cầu.
2. Gọi `get_product` để lấy thông tin sản phẩm.
3. Gọi `check_stock` để kiểm tra số lượng tồn.
4. Nếu sản phẩm không tồn tại, thông báo rõ.
5. Nếu số lượng tồn bằng 0, không khẳng định còn hàng.
6. Tổng hợp câu trả lời ngắn gọn bằng tiếng Việt.

## Output format

- Tên sản phẩm:
- Giá bán:
- Số lượng tồn kho:
- Tình trạng:
- Tư vấn:

## Constraints

- Không tự suy đoán giá hoặc tồn kho.
- Không tự tạo dữ liệu sản phẩm.
- Không được thay đổi dữ liệu tồn kho.
