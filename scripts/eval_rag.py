"""Measure retrieval quality: hit@1, hit@k and MRR on a labeled question set.

    python -m scripts.eval_rag
"""
from app.rag.pipeline import search_knowledge

# (question, string that must appear in the correct chunk)
CASES = [
    ("Mua rồi không thích thì trả lại được trong mấy ngày?", "30 ngày"),
    ("chinh sach doi tra trong bao lau", "30 ngày"),
    ("Trả hàng xong bao giờ nhận lại tiền?", "7 ngày làm việc"),
    ("đồ ngủ có đổi được không", "niêm phong"),
    ("Áo bị bung chỉ thì sao?", "chỉ"),
    ("bao hanh giay bao lau", "180 ngày"),
    ("Khoá kéo bị hỏng có được sửa không", "hoá kéo"),
    ("Có ship COD không?", "COD"),
    ("Shop nhận thanh toán bằng gì?", "ví điện tử"),
    ("Tôi chuyển tiền rồi mà đơn chưa được cập nhật", "15 phút"),
    ("Pending nghĩa là gì", "Pending"),
    ("Có được dùng 2 mã giảm giá một lúc không", "một"),
    ("Cao 1m65 nặng 55kg nữ mặc size gì", "Cân nặng"),
    ("chân dài 24cm đi giày size mấy", "bàn chân"),
    ("Đi đám cưới nên mặc gì?", "đám cưới"),
    ("Người thấp nên phối đồ thế nào", "Người thấp"),
    ("Giặt áo len thế nào cho không giãn", "phơi ngang"),
    ("Có giao hàng ra nước ngoài không", "lãnh thổ Việt Nam"),
    ("Shipper giao mấy lần nếu tôi vắng nhà", "3 lần"),
    ("Thông tin thẻ của tôi có bị lưu lại không", "không"),
    ("gặp nhân viên tư vấn ở đâu", "hotline"),
    ("xuất hoá đơn đỏ cho công ty", "VAT"),
]


def evaluate(k: int = 5) -> dict[str, float]:
    ranks = []
    for question, expected in CASES:
        hits = search_knowledge(question, k)
        rank = next((i for i, h in enumerate(hits, 1) if expected.lower() in h.text.lower()), None)
        ranks.append(rank)
        print(f"{rank or 'MISS':>5}  {question}  ->  {hits[0].metadata['title']}")
    total = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in ranks) / total,
        f"hit@{k}": sum(r is not None for r in ranks) / total,
        "mrr": sum(1 / r for r in ranks if r) / total,
    }


if __name__ == "__main__":
    print({name: round(value, 3) for name, value in evaluate().items()})
