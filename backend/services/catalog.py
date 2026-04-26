from functools import lru_cache
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
BOOKS_CSV_PATH = BASE_DIR / "books_data" / "books.csv"


@lru_cache(maxsize=1)
def load_books_catalog() -> pd.DataFrame:
    books = pd.read_csv(
        BOOKS_CSV_PATH,
        sep=";",
        encoding="latin-1",
        engine="python",
        on_bad_lines="skip",
    )
    books = books.rename(
        columns={
            "ISBN": "isbn",
            "Book-Title": "title",
            "Book-Author": "author",
            "Year-Of-Publication": "year",
            "Publisher": "publisher",
            "Image-URL-L": "image_url",
        }
    )
    books["isbn"] = books["isbn"].astype(str)
    books["search_text"] = (
        books["title"].fillna("")
        + " "
        + books["author"].fillna("")
        + " "
        + books["isbn"].fillna("")
    ).str.lower()
    return books


class CatalogService:
    def __init__(self) -> None:
        self._books = load_books_catalog()

    def search_books(self, query: str | None, limit: int = 20) -> list[dict[str, str | int | None]]:
        books = self._books
        if query:
            filtered = books[books["search_text"].str.contains(query.strip().lower(), na=False)]
        else:
            filtered = books

        columns = ["isbn", "title", "author", "year", "publisher", "image_url"]
        return filtered.loc[:, columns].head(limit).to_dict(orient="records")

    def get_book_by_isbn(self, isbn: str) -> dict[str, str | int | None] | None:
        matched = self._books[self._books["isbn"] == str(isbn)]
        if matched.empty:
            return None
        return matched.iloc[0][["isbn", "title", "author", "year", "publisher", "image_url"]].to_dict()


catalog_service = CatalogService()
