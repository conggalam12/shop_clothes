"""Generate consistent sample data for the whole database.

    python -m app.database.seed                # create tables + data, refuses if data already exists
    python -m app.database.seed --reset        # DROP all application tables and recreate them
    python -m app.database.seed --scale 0.1    # small dataset for testing
"""
import argparse
import json
import random
from collections import defaultdict
from datetime import datetime, timedelta

from faker import Faker
from sqlalchemy import Engine, func, insert, inspect, select, text
from sqlalchemy.orm import Session

from app.config import DOCUMENTS_DIR, ROOT_DIR, get_settings
from app.database.connection import get_engine
from app.database.models import (
    FAQ, Address, Base, Brand, Category, Coupon, Customer, Inventory, Invoice, Order, OrderItem, Payment, Product,
    ProductImage, ProductReview, ProductVariant, Promotion, Shipment, ShippingMethod, StorePolicy,
)
from app.utils import norm, slugify, utcnow

SEED_DIR = ROOT_DIR / "data" / "seed"
SIZES_FOR_GENDER = {"nam": ["39", "40", "41", "42", "43"], "nữ": ["36", "37", "38", "39"]}
CARE = {
    "cotton": "giặt máy dưới 30°C, lộn trái khi phơi", "linen": "giặt nhẹ, không vắt mạnh, là khi vải còn ẩm",
    "denim": "lộn trái, giặt nước lạnh, không dùng thuốc tẩy", "len": "giặt tay nước lạnh, phơi ngang, không sấy",
    "lua": "giặt tay nhẹ hoặc giặt khô, phơi trong bóng râm", "da": "lau khăn mềm hơi ẩm, tránh nước và nắng gắt",
    "polyester": "giặt máy, không dùng nước xả vải, không là nhiệt độ cao",
}
REVIEWS = {
    5: ["Chất vải đẹp, đúng mô tả, rất ưng.", "Giao nhanh, đóng gói cẩn thận, mặc vừa vặn.", "Mua lần hai rồi, vẫn rất hài lòng.",
        "Phom chuẩn, màu đẹp hơn ảnh."],
    4: ["Hàng đẹp, đường may ổn, giao hơi chậm.", "Vải mát, mặc thoải mái, màu lệch ảnh một chút.", "Đáng tiền, sẽ ủng hộ tiếp."],
    3: ["Tạm ổn so với giá.", "Hơi rộng so với bảng size, nên chọn nhỏ hơn.", "Chất vải bình thường."],
    2: ["Đường may còn chỉ thừa.", "Màu khác ảnh khá nhiều."],
    1: ["Nhận sai size, phải đổi lại.", "Không giống mong đợi."],
}


def _care_for(material: str) -> str:
    tokens = norm(material).split()
    return next((tip for key, tip in CARE.items() if key in tokens), "giặt theo hướng dẫn trên nhãn")


def _round_price(value: float) -> int:
    return max(10_000, round(value / 10_000) * 10_000 - 1_000)


class Seeder:
    def __init__(self, session: Session, scale: float, seed: int):
        self.db = session
        self.scale = scale
        self.rng = random.Random(seed)
        self.fake = Faker("vi_VN")
        self.fake.seed_instance(seed)
        self.now = utcnow()
        self.catalog = json.loads((SEED_DIR / "catalog.json").read_text(encoding="utf-8"))

    def n(self, full: int, minimum: int = 1) -> int:
        return max(minimum, round(full * self.scale))

    def _add(self, model, rows: list[dict]) -> None:
        for start in range(0, len(rows), 2000):
            self.db.execute(insert(model), rows[start:start + 2000])

    def _phone(self) -> str:
        return self.rng.choice(["09", "03", "07", "08"]) + "".join(self.rng.choices("0123456789", k=8))

    def _days_ago(self, low: float, high: float) -> datetime:
        return self.now - timedelta(days=self.rng.uniform(low, high))

    def run(self) -> None:
        self.customers()
        self.products()
        self.promotions()
        self.orders()
        self.reviews()
        self.knowledge()
        self._sync_sequences()

    def _sync_sequences(self) -> None:
        """Inserting explicit IDs does not advance the sequences, so they must be synchronized."""
        for table in Base.metadata.sorted_tables:
            if table.name == "conversations":
                continue
            self.db.execute(text(
                f"SELECT setval(pg_get_serial_sequence('{table.name}', 'id'), COALESCE(MAX(id), 0) + 1, false) FROM {table.name}"
            ))

    # ------------------------------------------------------------------ customers
    def customers(self) -> None:
        customers, self.addresses = [], {}
        rows = []
        for cid in range(1, self.n(1500, 30) + 1):
            gender = self.rng.choice(["nam", "nữ"])
            name = self.fake.name_male() if gender == "nam" else self.fake.name_female()
            phone, created = self._phone(), self._days_ago(400, 900)
            customers.append({
                "id": cid, "full_name": name, "phone": phone, "gender": gender, "is_guest": False,
                "email": f"{slugify(name).replace('-', '.')}{cid}@example.com", "created_at": created,
            })
            for i in range(self.rng.choice([1, 1, 2])):
                address = {
                    "id": len(rows) + 1, "customer_id": cid, "recipient_name": name, "phone": phone,
                    "address_line": f"{self.rng.randint(1, 400)} đường {self.fake.last_name()} {self.fake.first_name()}, "
                                    f"phường {self.rng.randint(1, 20)}",
                    "province": self.rng.choice(self.catalog["provinces"]), "is_default": i == 0, "created_at": created,
                }
                rows.append(address)
                if i == 0:
                    self.addresses[cid] = address
        self._add(Customer, customers)
        self._add(Address, rows)

    # ------------------------------------------------------------------ products, variants, stock
    def products(self) -> None:
        rng, cat = self.rng, self.catalog
        categories = [
            {"id": i, "name": c["name"], "slug": slugify(c["name"]), "description": c["description"]}
            for i, c in enumerate(cat["categories"], 1)
        ]
        brands = [
            {"id": i, "name": b, "slug": slugify(b), "description": f"{b} - thương hiệu thời trang Việt Nam."}
            for i, b in enumerate(cat["brands"], 1)
        ]
        self._add(Category, categories)
        self._add(Brand, brands)
        self._add(ShippingMethod, [{"id": i, "is_active": True, **s} for i, s in enumerate(cat["shipping_methods"], 1)])

        products, variants, inventory, images = [], [], [], []
        self.variants: dict[int, dict] = {}
        self.stock: dict[int, dict[str, dict]] = defaultdict(dict)
        total = self.n(700, 60)
        # Guarantee every category has a product; distribute the rest by weight.
        picks = list(range(len(cat["categories"])))
        picks += rng.choices(picks, weights=[c["weight"] for c in cat["categories"]], k=total - len(picks))
        used_names = set()
        for pid, index in enumerate(picks, 1):
            spec = cat["categories"][index]
            while True:
                brand, form = rng.choice(brands), rng.choice(spec["forms"])
                material, gender = rng.choice(spec["materials"]), rng.choice(spec["genders"])
                label = form.capitalize() if spec["name"] == "Phụ kiện" else f"{spec['name']} {form}"
                name = f"{label} {material.lower()} {gender} {brand['name']}"
                if name in used_names:
                    name += f" {rng.choice(['Xuân', 'Hạ', 'Thu', 'Đông'])} {rng.randint(10, 99)}"
                if name not in used_names:
                    break
            used_names.add(name)
            style = rng.choice(cat["styles"][spec["name"]])
            occasion = rng.choice(cat["occasions"][style])
            price = _round_price(rng.triangular(spec["price"][0], spec["price"][1], spec["price"][0] * 1.3))
            description = (
                f"{label} dành cho {gender if gender != 'unisex' else 'cả nam và nữ'}, chất liệu {material.lower()}, "
                f"phong cách {style}, phù hợp để {occasion}. {spec['description']} Bảo quản: {_care_for(material)}."
            )
            products.append({
                "id": pid, "name": name, "category_id": index + 1, "brand_id": brand["id"], "gender": gender,
                "material": material, "style": style, "occasion": occasion, "description": description,
                "base_price": price, "is_active": True, "created_at": self._days_ago(380, 700),
                "search_text": norm(f"{name} {spec['name']} {brand['name']} {material} {style} {occasion}"),
            })
            images.append({"id": pid, "product_id": pid, "url": f"/images/products/{pid}.svg", "alt_text": name, "position": 0})

            sizes = SIZES_FOR_GENDER[gender] if spec["kind"] == "shoes" else spec["sizes"]
            colors = rng.sample(list(cat["colors"]), k=3)
            combos = [(c, s) for c in colors for s in sizes]
            combos = rng.sample(combos, k=min(len(combos), rng.choice([3, 3, 4, 4])))
            for color, size in sorted(combos):
                vid = len(variants) + 1
                variant = {
                    "id": vid, "product_id": pid, "sku": f"P{pid:04d}-{slugify(color).replace('-', '').upper()}-{size.upper()}",
                    "color": color, "color_norm": norm(color), "size": size, "price_delta": 20_000 if size == "XL" else 0,
                }
                variants.append(variant)
                self.variants[vid] = {**variant, "name": name, "price": price + variant["price_delta"]}
                sold_out = rng.random() < 0.06
                for warehouse in cat["warehouses"]:
                    row = {
                        "id": len(inventory) + 1, "variant_id": vid, "warehouse": warehouse, "reserved": 0,
                        "quantity": 0 if sold_out else rng.choice([0, 2, 5, 8, 12, 20, 35]),
                    }
                    inventory.append(row)
                    self.stock[vid][warehouse] = row
        self._add(Product, products)
        self._add(ProductVariant, variants)
        self._add(ProductImage, images)
        self.inventory_rows = inventory  # written once the stock held by unpaid orders is known
        self.product_ids = [p["id"] for p in products]

    # ------------------------------------------------------------------ promotions
    def promotions(self) -> None:
        rng, rows = self.rng, []
        scopes = (["product"] * 50 + ["category"] * 14 + ["brand"] * 14 + ["store"] * 2)
        for i, scope in enumerate(scopes, 1):
            phase = rng.choices(["active", "past", "future"], weights=[4, 4, 2])[0]
            if scope == "store":
                phase = "past"
            if phase == "active":
                start, end = self._days_ago(1, 20), self.now + timedelta(days=rng.uniform(15, 90))
            elif phase == "past":
                start = self._days_ago(60, 300)
                end = start + timedelta(days=rng.randint(5, 30))
            else:
                start = self.now + timedelta(days=rng.uniform(5, 40))
                end = start + timedelta(days=rng.randint(5, 30))
            percent = rng.choice([10, 15, 20, 25, 30, 50] if scope == "product" else [5, 10, 15, 20])
            row = {"id": i, "discount_percent": percent, "starts_at": start, "ends_at": end, "is_active": True,
                   "product_id": None, "category_id": None, "brand_id": None}
            if scope == "product":
                row["product_id"] = rng.choice(self.product_ids)
                target = "sản phẩm chọn lọc"
            elif scope == "category":
                index = rng.randrange(len(self.catalog["categories"]))
                row["category_id"], target = index + 1, self.catalog["categories"][index]["name"]
            elif scope == "brand":
                index = rng.randrange(len(self.catalog["brands"]))
                row["brand_id"], target = index + 1, f"thương hiệu {self.catalog['brands'][index]}"
            else:
                target = "toàn cửa hàng"
            row["name"] = f"Giảm {percent}% {target}"
            row["description"] = f"Giảm trực tiếp {percent}% cho {target} trong thời gian khuyến mãi."
            rows.append(row)
        self._add(Promotion, rows)

        fixed = [
            ("CHAOBAN10", "Giảm 10% cho đơn từ 300.000đ, tối đa 100.000đ", "percent", 10, 100_000, 300_000, None, True, "active"),
            ("GIAM50K", "Giảm 50.000đ cho đơn từ 500.000đ", "fixed", 50_000, None, 500_000, 5000, True, "active"),
            ("MOC100", "Giảm 100.000đ cho đơn từ 1.000.000đ", "fixed", 100_000, None, 1_000_000, 2000, True, "active"),
            ("HETHAN20", "Giảm 20% (đã hết hạn)", "percent", 20, 200_000, 0, None, False, "past"),
            ("HETLUOT", "Giảm 30% (đã hết lượt)", "percent", 30, 300_000, 0, 0, False, "active"),
        ]
        coupons = []
        for i in range(60):
            if i < len(fixed):
                code, desc, kind, value, cap, minimum, limit, public, phase = fixed[i]
            else:
                kind = rng.choice(["percent", "fixed"])
                value = rng.choice([5, 10, 15, 20]) if kind == "percent" else rng.choice([20_000, 30_000, 50_000, 80_000])
                cap = rng.choice([50_000, 100_000, 150_000]) if kind == "percent" else None
                minimum, limit = rng.choice([200_000, 300_000, 500_000, 800_000]), rng.choice([1000, 3000, 5000])
                code, public, phase = f"KM{i:02d}{value if kind == 'percent' else value // 1000}", False, rng.choice(["active", "past"])
                desc = f"Giảm {value}%" if kind == "percent" else f"Giảm {value:,}đ".replace(",", ".")
                desc += f" cho đơn từ {minimum:,}đ".replace(",", ".")
            coupons.append({
                "id": i + 1, "code": code, "description": desc, "discount_type": kind, "discount_value": value,
                "max_discount": cap, "min_order": minimum, "usage_limit": limit, "used_count": 0, "is_public": public,
                "starts_at": self._days_ago(365, 400), "is_active": True,
                "ends_at": self.now + timedelta(days=180) if phase == "active" else self._days_ago(5, 60),
            })
        self.coupons = coupons  # written after used_count is computed from the orders

    # ------------------------------------------------------------------ orders, invoices, payments, shipments
    def orders(self) -> None:
        rng = self.rng
        orders, items, invoices, payments, shipments = [], [], [], [], []
        self.delivered: list[tuple[int, int, datetime]] = []
        shipping = self.catalog["shipping_methods"]
        variant_ids, customer_ids = list(self.variants), list(self.addresses)
        usable_coupons = [c for c in self.coupons if c["usage_limit"] != 0]
        ttl = timedelta(minutes=get_settings().order_payment_ttl_minutes)

        for oid in range(1, self.n(4000, 60) + 1):
            status = rng.choices(
                ["delivered", "shipped", "processing", "paid", "awaiting_payment", "cancelled"],
                weights=[72, 6, 5, 4, 1, 12],
            )[0]
            created = {
                "delivered": lambda: self._days_ago(8, 360), "shipped": lambda: self._days_ago(1, 3),
                "processing": lambda: self._days_ago(0.3, 1.5), "paid": lambda: self._days_ago(0.05, 0.5),
                "awaiting_payment": lambda: self._days_ago(0, 0.02), "cancelled": lambda: self._days_ago(1, 360),
            }[status]()
            customer_id = rng.choice(customer_ids)
            address = self.addresses[customer_id]
            subtotal = 0
            for vid in rng.sample(variant_ids, k=rng.choices([1, 2, 3, 4], weights=[35, 35, 20, 10])[0]):
                variant = self.variants[vid]
                product_id = variant["product_id"]
                quantity = rng.choices([1, 2, 3], weights=[80, 15, 5])[0]
                allocations = None
                if status == "awaiting_payment":
                    allocations = self._reserve(vid, quantity)
                    if not allocations:
                        continue
                unit = variant["price"]
                if rng.random() < 0.25:
                    unit = _round_price(unit * rng.choice([0.9, 0.85, 0.8]))
                items.append({
                    "id": len(items) + 1, "order_id": oid, "variant_id": vid, "product_name": variant["name"],
                    "color": variant["color"], "size": variant["size"], "list_price": variant["price"], "unit_price": unit,
                    "quantity": quantity, "line_total": unit * quantity, "allocations": allocations,
                })
                subtotal += unit * quantity
                if status == "delivered":
                    self.delivered.append((product_id, customer_id, created))
            if subtotal == 0:  # every item was out of stock: skip this order
                continue

            coupon, discount = None, 0
            if rng.random() < 0.2:
                candidates = [c for c in usable_coupons if c["min_order"] <= subtotal and c["ends_at"] > created]
                if candidates:
                    coupon = rng.choice(candidates)
                    discount = (min(subtotal * coupon["discount_value"] // 100, coupon["max_discount"])
                                if coupon["discount_type"] == "percent" else min(coupon["discount_value"], subtotal))
                    if status != "cancelled":
                        coupon["used_count"] += 1
            allowed = [i for i, s in enumerate(shipping) if not s["provinces"] or address["province"] in s["provinces"]]
            method_index = rng.choice(allowed)
            method = shipping[method_index]
            goods = subtotal - discount
            fee = 0 if method["free_from"] is not None and goods >= method["free_from"] else method["fee"]
            total = goods + fee
            stamp = created.strftime("%y%m%d")
            orders.append({
                "id": oid, "code": f"DH{stamp}-{oid:05d}", "customer_id": customer_id, "status": status,
                "recipient_name": address["recipient_name"], "phone": address["phone"],
                "address_line": address["address_line"], "province": address["province"], "subtotal": subtotal,
                "coupon_id": coupon["id"] if coupon else None, "coupon_discount": discount,
                "shipping_method_id": method_index + 1, "shipping_fee": fee, "total": total, "created_at": created,
                "expires_at": self.now + ttl if status == "awaiting_payment" else created + ttl,
            })

            is_paid = status in ("delivered", "shipped", "processing", "paid")
            paid_at = created + timedelta(minutes=rng.uniform(1, 30)) if is_paid else None
            invoices.append({
                "id": len(invoices) + 1, "invoice_number": f"HD{stamp}-{oid:05d}", "order_id": oid, "amount": total,
                "status": "paid" if is_paid else "void" if status == "cancelled" else "unpaid",
                "issued_at": created, "paid_at": paid_at,
            })
            outcomes = ["Success"] if is_paid else ["Pending"] if status == "awaiting_payment" else [rng.choice(["Failed", "Cancelled"])]
            if is_paid and rng.random() < 0.06:
                outcomes.insert(0, "Failed")
            for outcome in outcomes:
                pay_id = len(payments) + 1
                payments.append({
                    "id": pay_id, "order_id": oid, "txn_ref": f"SEED{pay_id:07d}", "gateway": "mock", "amount": total,
                    "gateway_txn_id": f"GW{pay_id:09d}" if outcome == "Success" else None,
                    "method": rng.choice(["bank_transfer", "e_wallet", "card"]), "status": outcome, "created_at": created,
                    "failure_reason": "Giao dịch bị từ chối" if outcome == "Failed" else None, "needs_refund": False,
                    "confirmed_at": paid_at if outcome == "Success" else None,
                })
            if is_paid:
                shipped = created + timedelta(hours=rng.uniform(6, 20)) if status in ("delivered", "shipped") else None
                shipments.append({
                    "id": len(shipments) + 1, "order_id": oid, "tracking_code": f"VD{oid:08d}",
                    "carrier": rng.choice(["Giao Hàng Việt", "Nhanh Express", "Bưu Chính 24h"]),
                    "status": {"delivered": "delivered", "shipped": "in_transit"}.get(status, "preparing"),
                    "shipped_at": shipped,
                    "delivered_at": shipped + timedelta(days=rng.uniform(1, 5)) if status == "delivered" else None,
                    "estimated_delivery": created + timedelta(days=method["max_days"] + 1),
                })
        self._add(Inventory, self.inventory_rows)
        self._add(Coupon, self.coupons)
        for model, rows in ((Order, orders), (OrderItem, items), (Invoice, invoices), (Payment, payments), (Shipment, shipments)):
            self._add(model, rows)

    def _reserve(self, variant_id: int, quantity: int) -> dict | None:
        for warehouse, row in self.stock[variant_id].items():
            if row["quantity"] - row["reserved"] >= quantity:
                row["reserved"] += quantity
                return {warehouse: quantity}
        return None

    def reviews(self) -> None:
        """Only customers who have received the product leave reviews."""
        rows, seen = [], set()
        target = self.n(1500, 20)
        self.rng.shuffle(self.delivered)
        for product_id, customer_id, created in self.delivered:
            if len(rows) >= target:
                break
            if (product_id, customer_id) in seen:
                continue
            seen.add((product_id, customer_id))
            rating = self.rng.choices([5, 4, 3, 2, 1], weights=[50, 30, 12, 5, 3])[0]
            rows.append({
                "id": len(rows) + 1, "product_id": product_id, "customer_id": customer_id, "rating": rating,
                "comment": self.rng.choice(REVIEWS[rating]), "created_at": created + timedelta(days=7),
            })
        self._add(ProductReview, rows)

    # ------------------------------------------------------------------ FAQs & policies
    def knowledge(self) -> None:
        faqs = [
            {"topic": t, "question": q, "answer": a}
            for t, q, a in json.loads((SEED_DIR / "faqs.json").read_text(encoding="utf-8"))
        ]
        for spec in self.catalog["categories"]:
            name, lower = spec["name"], spec["name"].lower()
            sizes = ", ".join(spec["sizes"])
            styles = self.catalog["styles"][name]
            occasions = sorted({o for s in styles for o in self.catalog["occasions"][s]})
            care = "; ".join(dict.fromkeys(f"{m}: {_care_for(m)}" for m in spec["materials"]))
            faqs += [{"topic": f"Danh mục {name}", "question": q, "answer": a} for q, a in [
                (f"{name} có những size nào?", f"{name} có các size: {sizes}. Size còn hàng tuỳ từng mẫu, trợ lý sẽ kiểm tra tồn kho giúp bạn."),
                (f"{name} làm từ chất liệu gì?", f"{name} tại cửa hàng có các chất liệu: {', '.join(spec['materials'])}."),
                (f"Cách giặt và bảo quản {lower}?", f"Bảo quản theo chất liệu. {care}."),
                (f"{name} phù hợp mặc dịp nào?", f"{name} phù hợp để {', '.join(occasions)}."),
                (f"Có những kiểu {lower} nào?", f"Các kiểu {lower}: {', '.join(spec['forms'])}. {spec['description']}"),
            ]]
        self._add(FAQ, [{"id": i, **f} for i, f in enumerate(faqs, 1)])

        policies = []
        for i, path in enumerate(sorted((DOCUMENTS_DIR / "policies").glob("*.md")), 1):
            content = path.read_text(encoding="utf-8").strip()
            policies.append({
                "id": i, "policy_type": path.stem, "title": content.splitlines()[0].lstrip("# "), "content": content,
            })
        self._add(StorePolicy, policies)


def create_schema(engine: Engine) -> None:
    Base.metadata.create_all(engine)


def seed_database(engine: Engine, *, reset: bool = False, scale: float = 1.0, seed: int = 42) -> dict[str, int]:
    if reset:
        Base.metadata.drop_all(engine)
    create_schema(engine)
    with Session(engine) as session:
        if session.scalar(select(func.count()).select_from(Product)):
            raise RuntimeError("Database đã có dữ liệu. Dùng --reset để xoá và tạo lại.")
        Seeder(session, scale, seed).run()
        session.commit()
        return {
            t.name: session.scalar(select(func.count()).select_from(t)) for t in Base.metadata.sorted_tables
        }


def is_seeded(engine: Engine) -> bool:
    if not inspect(engine).has_table("products"):
        return False
    with Session(engine) as session:
        return bool(session.scalar(select(func.count()).select_from(Product)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reset", action="store_true", help="xoá toàn bộ bảng của ứng dụng rồi tạo lại")
    parser.add_argument("--if-empty", action="store_true", help="bỏ qua (không báo lỗi) nếu đã có dữ liệu")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.if_empty and is_seeded(get_engine()):
        create_schema(get_engine())
        print("Database đã có dữ liệu, bỏ qua bước seed.")
        return
    try:
        counts = seed_database(get_engine(), reset=args.reset, scale=args.scale, seed=args.seed)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
    for table, count in counts.items():
        print(f"{table:<20}{count:>8}")


if __name__ == "__main__":
    main()
