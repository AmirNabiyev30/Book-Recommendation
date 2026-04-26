import csv

from sqlalchemy.orm import Session

from backend.db.schema import Base, Book, Rating, User, engine, session_local


def ingest_users(db: Session, filepath: str) -> None:
    with open(filepath, "r", encoding="latin-1") as file:
        count = 0
        reader = csv.DictReader(file, delimiter=";")
        for row in reader:
            db.add(
                User(
                    id=int(row["User-ID"]),
                    location=row["Location"],
                    age=int(row["Age"]) if row["Age"].isdigit() else None,
                )
            )
            count += 1
            if count % 1000 == 0:
                db.commit()
        db.commit()
        print(f"Ingested {count} users")


def ingest_books(db: Session, filepath: str) -> None:
    with open(filepath, "r", encoding="latin-1") as file:
        count = 0
        reader = csv.DictReader(file, delimiter=";")
        for row in reader:
            db.add(
                Book(
                    isbn=row["ISBN"],
                    title=row["Book-Title"],
                    author=row["Book-Author"],
                    year=int(row["Year-Of-Publication"]) if row["Year-Of-Publication"].isdigit() else None,
                )
            )
            count += 1
            if count % 1000 == 0:
                db.commit()
        db.commit()
        print(f"Ingested {count} books")


def ingest_ratings(db: Session, filepath: str) -> None:
    with open(filepath, "r", encoding="latin-1") as file:
        count = 0
        reader = csv.DictReader(file, delimiter=";")
        for row in reader:
            db.add(
                Rating(
                    isbn=row["ISBN"],
                    user_id=int(row["User-ID"]),
                    rating=int(row["Book-Rating"]),
                )
            )
            count += 1
            if count % 1000 == 0:
                db.commit()
        db.commit()
        print(f"Ingested {count} ratings")


def main() -> None:
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    db = session_local()
    try:
        ingest_users(db, "./backend/books_data/users.csv")
        ingest_books(db, "./backend/books_data/books.csv")
        ingest_ratings(db, "./backend/books_data/ratings.csv")
    except Exception as exc:
        print(f"Error during ingestion: {exc}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
