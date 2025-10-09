# init_db.py
from __future__ import annotations
import os
from datetime import datetime
from typing import List, Optional

from sqlalchemy import (
    create_engine, String, Text, Integer, BigInteger, Boolean,
    Date, DateTime, ForeignKey, Numeric, CheckConstraint, Index, func, UniqueConstraint
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker


def get_db_url() -> str:
    return os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://postgres:postgres@localhost:5432/postgres"
    )


class Base(DeclarativeBase):
    pass


# -------------------
# Models
# -------------------

class Product(Base):
    __tablename__ = "products"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[Optional[str]] = mapped_column(String(100))
    description: Mapped[Optional[str]] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # relationships
    purchases: Mapped[List["Purchase"]] = relationship(back_populates="product", cascade="all, delete-orphan")
    sales: Mapped[List["Sale"]] = relationship(back_populates="product", cascade="all, delete-orphan")

    __table_args__ = (
        UniqueConstraint("name", "category", name="uq_products_name_category"),
        Index("ix_products_name", "name"),
        Index("ix_products_category", "category"),
    )


class Supplier(Base):
    __tablename__ = "suppliers"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False, unique=True)
    city: Mapped[Optional[str]] = mapped_column(String(120))
    address: Mapped[Optional[str]] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # relationships
    purchases: Mapped[List["Purchase"]] = relationship(back_populates="supplier", cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_suppliers_city", "city"),
    )


class Purchase(Base):
    __tablename__ = "purchases"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="RESTRICT"), nullable=False, index=True)
    supplier_id: Mapped[int] = mapped_column(ForeignKey("suppliers.id", ondelete="RESTRICT"), nullable=False, index=True)
    purchase_date: Mapped[datetime] = mapped_column(Date, nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_cost: Mapped[float] = mapped_column(Numeric(12, 2), nullable=False)

    # relationships
    product: Mapped[Product] = relationship(back_populates="purchases")
    supplier: Mapped[Supplier] = relationship(back_populates="purchases")

    __table_args__ = (
        CheckConstraint("quantity > 0", name="ck_purchases_quantity_pos"),
        CheckConstraint("unit_cost >= 0", name="ck_purchases_unit_cost_nonneg"),
        Index("ix_purchases_product_supplier_date", "product_id", "supplier_id", "purchase_date"),
    )


class Sale(Base):
    __tablename__ = "sales"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="RESTRICT"), nullable=False, index=True)
    sale_date: Mapped[datetime] = mapped_column(Date, nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price: Mapped[float] = mapped_column(Numeric(12, 2), nullable=False)

    # relationships
    product: Mapped[Product] = relationship(back_populates="sales")

    __table_args__ = (
        CheckConstraint("quantity > 0", name="ck_sales_quantity_pos"),
        CheckConstraint("unit_price >= 0", name="ck_sales_unit_price_nonneg"),
        Index("ix_sales_product_date", "product_id", "sale_date"),
    )


def main() -> None:
    engine = create_engine(get_db_url(), echo=True, future=True)
    Base.metadata.create_all(engine)
    print("✅ Tables created (or already existed).")


if __name__ == "__main__":
    main()
