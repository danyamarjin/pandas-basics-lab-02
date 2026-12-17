"""Тема 2. Основы Pandas. Запуск из каталога работы: python lab.py."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def employees():
    # 1. Создание и первичный осмотр
    print(pd.Series([15, 20, 35], index=["a", "b", "c"]))
    df = pd.DataFrame({
        "name": ["Ирина", "Антон", "Олег", "Майя", "Юлия", "Никита", "Софья"],
        "department": ["IT", "HR", "IT", "Продажи", "IT", "HR", "Продажи"],
        "salary": [95000, 64000, None, 71000, 80000, 72000, 83000],
        "bonus": [5000, None, 3000, 8000, None, 500, 3000],
        "hire_date": pd.date_range("2023-01-01", periods=7, freq="MS"),
    })
    print(df.head(), df.tail(), sep="\n")
    df.info()
    print(df.describe())

    # 2. Выборки и вычисляемый столбец
    print(df.loc[df.department == "IT", ["name", "salary"]])
    print(df.iloc[:3, :2])
    print(df.loc[df.salary > 70000])
    df["total_comp"] = df.salary + df.bonus.fillna(0)
    df = df.drop(columns="hire_date")

    # 3. После восстановления зарплаты пересчитываем компенсацию.
    print(df.isna().sum())
    df["salary"] = df.salary.fillna(df.groupby("department").salary.transform("mean"))
    df["bonus"] = df.bonus.fillna(0)
    df = df.dropna(subset=["salary"]).copy()
    df["total_comp"] = df.salary + df.bonus

    # 4. Группировка и сводная таблица
    stats = df.groupby("department").agg(
        mean_salary=("salary", "mean"), max_bonus=("bonus", "max"), count=("name", "size")
    )
    print(stats.sort_values("mean_salary", ascending=False))
    print(df.pivot_table(index="department", values="salary", aggfunc="mean"))

    # 5. Объединение и добавление строки
    managers = pd.DataFrame({"department": ["IT", "HR", "Продажи"],
                             "manager": ["Иван", "Мария", "Сергей"]})
    df = df.merge(managers, how="left", on="department", validate="many_to_one")
    new = pd.DataFrame([dict(name="Алла", department="HR", salary=78000,
                             bonus=2000, total_comp=80000, manager="Мария")])
    df = pd.concat([df, new], ignore_index=True)
    assert df.total_comp.eq(df.salary + df.bonus).all()

    # 6. Итоговый анализ
    print(df.nlargest(3, "total_comp"))
    print(df.assign(above=df.salary > 75000).groupby("department").agg(
        salary=("salary", "mean"), bonus=("bonus", "mean"), share=("above", "mean")
    ))


def priority(row):
    if row.status in {"cancelled", "returned"}:
        return "archive"
    if row.revenue >= 20000 and row.delivery_days <= 3:
        return "A"
    return "B" if row.revenue >= 5000 else "C"


def orders():
    # 7. Нормализация и выручка
    df1 = pd.read_csv(ROOT / "orders.csv")
    df1["client_clean"] = df1.client.str.strip().str.title()
    df1["city_clean"] = df1.city.str.strip().str.title()
    df1["category_clean"] = df1.category.str.strip().str.lower()
    df1["product_clean"] = df1["product"].str.strip().str.upper()
    df1["revenue"] = (df1.qty * df1.price * (1 - df1.discount)).round(2)

    # 8. Сортировка всех строк и плотный ранг
    df2 = df1.assign(revenue_rank=df1.revenue.rank(method="dense", ascending=False).astype(int))
    df2 = df2.sort_values(["revenue", "order_date"], ascending=[False, True])

    # 9. Календарные признаки
    date = pd.to_datetime(df2.order_date)
    df3 = df2.assign(order_date=date, order_year=date.dt.year, order_month=date.dt.month,
                     order_quarter=date.dt.quarter, order_weekday=date.dt.day_name(),
                     is_weekend=date.dt.weekday >= 5,
                     delivery_date=date + pd.to_timedelta(df2.delivery_days, unit="D"),
                     days_to_month_end=date.dt.days_in_month - date.dt.day)

    # 10. Максимальная выручка стоит первой в каждой группе.
    keys = ["client_clean", "order_date", "product_clean"]
    df4 = df3.assign(duplicate_group_flag=df3.duplicated(keys, keep=False))
    df4 = df4.drop_duplicates(keys).sort_values("order_id")
    assert df4.set_index(keys).revenue.sort_index().equals(df3.groupby(keys).revenue.max())

    # 11. Сегменты и статусы
    statuses = {"new": "новый", "paid": "оплачен", "shipped": "отправлен",
                "cancelled": "отменён", "returned": "возврат"}
    df5 = df4.assign(
        revenue_segment=pd.cut(df4.revenue, [0, 1000, 5000, 20000, float("inf")],
                               right=False, labels=["low", "medium", "high", "vip"]),
        status_ru=df4.status.map(statuses), promo_used=df4.promo_code.ne("NO_PROMO")
    )
    # 12. Приоритет и итоговый файл
    df6 = df5.assign(priority=df5.apply(priority, axis=1))
    df6["manager_email"] = df6.manager.str.lower().str.split().str.join(".") + "@shop.ru"
    df6["final_comment"] = df6.client_clean + ": " + df6.priority + ", " + df6.revenue_segment.astype(str)
    assert df6.status_ru.notna().all() and df6.revenue_segment.notna().all()
    df6.to_csv(ROOT / "orders_final.csv", index=False, encoding="utf-8-sig")
    print(f"Заказы: {len(df1)} строк, после удаления дублей — {len(df6)}")
    print(df6[["order_id", "final_comment"]].to_string(index=False))


if __name__ == "__main__":
    employees()
    orders()
