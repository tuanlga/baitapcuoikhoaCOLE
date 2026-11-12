# Mục tiêu: xây dựng mcp server cung cấp các công cụ về tư vấn sản phẩm
# Cách thức cài đặt: pip install -r requirements.txt 

# Thư viện cho việc tạo MCP 
# Để cho dễ nhớ, mọi người cứ nhớ API ta có FastAPI còn MCP ta có FastMCP
from mcp.server.fastmcp import FastMCP

# Khởi tạo MCP Server
mcp = FastMCP("Tư vấn sản phẩm")

# Dữ liệu giả lập
PRODUCTS = {
    "SP001": {
        "name": "Laptop Dell",
        "price": 25000000,
        "stock": 10,
    },
    "SP002": {
        "name": "Chuột Logitech",
        "price": 350000,
        "stock": 25,
    },
}

# Bản chất nó khá giống mọi người định nghĩa công cụ 
# ta thay tool -> mcp.tool()
# Cách viết tên công cụ và mô tả công cụ giống những gì ta học
# về tool calling hay function calling

# MCP tool 1
@mcp.tool()
def get_product(product_id: str) -> dict:
    """Tra cứu thông tin sản phẩm theo mã."""
    return PRODUCTS.get(
        product_id,
        {"error": "Không tìm thấy sản phẩm"}
    )


# MCP Tool 2
@mcp.tool()
def check_stock(product_id: str) -> dict:
    """Kiểm tra tồn kho của một sản phẩm."""
    product = PRODUCTS.get(product_id)

    if product is None:
        return {"error": "Không tìm thấy sản phẩm"}

    return {
        "product_id": product_id,
        "stock": product["stock"],
        "available": product["stock"] > 0,
    }


# MCP Resource (cung cấp tài liệu thông tin về sản phẩm)
@mcp.resource("product://{product_id}")
def product_resource(product_id: str) -> str:
    """Đọc thông tin sản phẩm."""
    return str(PRODUCTS.get(product_id, {}))


# MCP Prompt (cung cấp prompt mẫu cho tra cứu tồn kho và tư vấn)
@mcp.prompt()
def product_advice(product_id: str) -> str:
    """Tạo prompt tư vấn sản phẩm."""
    return (
        f"Hãy tra cứu sản phẩm {product_id}, "
        "kiểm tra tồn kho và tư vấn khách hàng."
    )


if __name__ == "__main__":
    mcp.run(transport="streamable-http") # có thể đổi sang stdio




