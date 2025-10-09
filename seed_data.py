#seed_data.py
from __future__ import annotations
import os
import random
from datetime import date, timedelta
from decimal import Decimal
from typing import List

from faker import Faker
from sqlalchemy import create_engine, select, func
from sqlalchemy.orm import sessionmaker

# از همان مدل‌های فایل قبلی استفاده می‌کنیم
from CreatTable import Base, Product, Supplier, Purchase, Sale, get_db_url


def d(x: float) -> Decimal:
    """to Decimal with 2 dp."""
    return Decimal(str(round(x, 2)))


def random_date_between(start: date, end: date) -> date:
    delta = (end - start).days
    return start + timedelta(days=random.randint(0, max(delta, 0)))


def main() -> None:
    # پیکربندی
    DB_URL = get_db_url()
    NUM_PRODUCTS = int(os.getenv("SEED_NUM_PRODUCTS", "10"))
    NUM_SUPPLIERS = int(os.getenv("SEED_NUM_SUPPLIERS", "5"))
    MIN_PURCHASES_PER_PRODUCT = int(os.getenv("SEED_MIN_PURCHASES_PER_PRODUCT", "2"))
    MAX_PURCHASES_PER_PRODUCT = int(os.getenv("SEED_MAX_PURCHASES_PER_PRODUCT", "5"))
    MIN_SALES_PER_PRODUCT = int(os.getenv("SEED_MIN_SALES_PER_PRODUCT", "3"))
    MAX_SALES_PER_PRODUCT = int(os.getenv("SEED_MAX_SALES_PER_PRODUCT", "8"))

    fake = Faker()
    # اگر دیتا فارسی می‌خواهی: Faker('fa_IR')

    engine = create_engine(DB_URL, echo=False, future=True)
    Session = sessionmaker(bind=engine, expire_on_commit=False, future=True)

    with Session() as session:
        # -------------------------
        # 1) محصولات
        # -------------------------
        categories = [
            "Beverages", "Snacks", "Dairy", "Bakery",
            "Produce", "Personal Care", "Household", "Electronics"
        ]

        products: List[Product] = []
        for _ in range(NUM_PRODUCTS):
            name = fake.unique.catch_phrase()[:180]  # یک نام نسبتاً واقعی
            category = random.choice(categories)
            description = fake.sentence(nb_words=14)
            products.append(Product(name=name, category=category, description=description))

        session.add_all(products)

        # -------------------------
        # 2) تامین‌کنندگان
        # -------------------------
        suppliers: List[Supplier] = []
        for _ in range(NUM_SUPPLIERS):
            sname = fake.unique.company()[:190]
            city = fake.city()
            address = fake.address().replace("\n", ", ")
            suppliers.append(Supplier(name=sname, city=city, address=address))

        session.add_all(suppliers)
        session.flush()  # تا id ها داشته باشند

        # -------------------------
        # 3) خریدها (Purchases)
        # -------------------------
        today = date.today()
        a_year_ago = today - timedelta(days=365)

        purchases: List[Purchase] = []
        avg_cost_by_product: dict[int, Decimal] = {}

        for p in products:
            n = random.randint(MIN_PURCHASES_PER_PRODUCT, MAX_PURCHASES_PER_PRODUCT)
            product_costs: List[Decimal] = []

            for _ in range(n):
                supplier = random.choice(suppliers)
                purchase_date = random_date_between(a_year_ago, today - timedelta(days=14))  # فروش‌ها کمی بعدتر رخ دهند
                quantity = random.randint(20, 300)

                # هزینه واحد: بر اساس دسته، بازه‌ای منطقی
                base = {
                    "Beverages": (0.3, 2.0),
                    "Snacks": (0.2, 1.5),
                    "Dairy": (0.4, 3.0),
                    "Bakery": (0.2, 2.5),
                    "Produce": (0.1, 1.2),
                    "Personal Care": (1.0, 6.0),
                    "Household": (0.5, 5.0),
                    "Electronics": (10.0, 120.0),
                }.get(p.category or "", (0.5, 10.0))

                unit_cost = d(random.uniform(*base))
                product_costs.append(unit_cost)

                purchases.append(Purchase(
                    product_id=p.id,
                    supplier_id=supplier.id,
                    purchase_date=purchase_date,
                    quantity=quantity,
                    unit_cost=unit_cost,
                ))

            # میانگین هزینه برای قیمت‌گذاری فروش
            avg_cost = d(float(sum(product_costs)) / max(len(product_costs), 1))
            avg_cost_by_product[p.id] = avg_cost

        session.add_all(purchases)
        session.flush()

        # -------------------------
        # 4) فروش‌ها (Sales)
        # -------------------------
        sales: List[Sale] = []

        # حداقل تاریخ فروش = کمی بعد از اولین خرید همان محصول
        first_purchase_by_product: dict[int, date] = {
            p.id: min((pu.purchase_date for pu in purchases if pu.product_id == p.id), default=a_year_ago)
            for p in products
        }

        for p in products:
            n = random.randint(MIN_SALES_PER_PRODUCT, MAX_SALES_PER_PRODUCT)
            base_date = first_purchase_by_product.get(p.id, a_year_ago) + timedelta(days=3)

            # قیمت فروش = میانگین هزینه × مارک‌آپ (۲۰٪ تا ۶۰٪)
            avg_cost = avg_cost_by_product[p.id]
            markup = random.uniform(1.2, 1.6)
            unit_price_base = d(float(avg_cost) * markup)

            for _ in range(n):
                sale_date = random_date_between(base_date, today)
                # مقدار فروش، معقول‌تر از خرید
                quantity = random.randint(5, 150)

                # کمی نوسان قیمت در فروش‌های مختلف
                jitter = random.uniform(-0.07, 0.08)  # -7% تا +8%
                unit_price = d(float(unit_price_base) * (1.0 + jitter))
                if unit_price < 0:
                    unit_price = d(0.01)

                sales.append(Sale(
                    product_id=p.id,
                    sale_date=sale_date,
                    quantity=quantity,
                    unit_price=unit_price,
                ))

        session.add_all(sales)

        session.commit()
        print(f"✅ Seed completed: {len(products)} products, {len(suppliers)} suppliers, "
              f"{len(purchases)} purchases, {len(sales)} sales.")


if __name__ == "__main__":
    main()
