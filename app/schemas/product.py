from typing import Literal

from pydantic import BaseModel, Field


class ProductSearchParams(BaseModel):
    """Search filters shared by the agent's tool and the REST API."""
    query: str | None = Field(None, description="Mô tả nhu cầu bằng lời: phong cách, dịp mặc, chất liệu, tên sản phẩm")
    category: str | None = Field(None, description="Tên danh mục, ví dụ 'Áo sơ mi'")
    brand: str | None = Field(None, description="Tên thương hiệu")
    gender: Literal["nam", "nữ", "unisex"] | None = None
    color: str | None = Field(None, description="Màu tiếng Việt, ví dụ 'đen', 'xanh navy'")
    size: str | None = Field(None, description="Size, ví dụ 'M', '30', '41'")
    min_price: int | None = Field(None, ge=0, description="Giá thấp nhất, đơn vị VND")
    max_price: int | None = Field(None, ge=0, description="Giá cao nhất, đơn vị VND")
    in_stock_only: bool = True
    sort: Literal["relevance", "price_asc", "price_desc", "discount"] = "relevance"
    limit: int = Field(6, ge=1, le=20)


class ProductCard(BaseModel):
    id: int
    name: str
    category: str
    brand: str
    gender: str
    material: str
    price: int
    list_price: int
    discount_percent: int
    colors: list[str]
    sizes: list[str]
    image: str
