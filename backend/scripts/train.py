import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from backend.models import FactorizationModel


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "books_data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RATINGS_CSV_PATH = DATA_DIR / "ratings.csv"
BOOKS_CSV_PATH = DATA_DIR / "books.csv"


DEFAULT_PARAMS = {
    "num_factors": 60,
    "lr": 0.01,
    "weight_decay": 0.0001,
    "epochs": 25,
    "batch_size": 4096,
    "test_size": 0.2,
    "random_state": 42,
}


def load_explicit_ratings() -> pd.DataFrame:
    ratings = pd.read_csv(
        RATINGS_CSV_PATH,
        sep=";",
        encoding="latin-1",
        engine="python",
        on_bad_lines="skip",
    )
    books = pd.read_csv(
        BOOKS_CSV_PATH,
        sep=";",
        encoding="latin-1",
        usecols=["ISBN"],
        engine="python",
        on_bad_lines="skip",
    )

    ratings = ratings.rename(
        columns={
            "User-ID": "user_id",
            "ISBN": "isbn",
            "Book-Rating": "rating",
        }
    )
    ratings["isbn"] = ratings["isbn"].astype(str)
    ratings = ratings[ratings["rating"] > 0].copy()
    ratings = ratings[ratings["isbn"].isin(books["ISBN"].astype(str))].copy()
    return ratings


def build_index_mappings(ratings: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
    prepared = ratings.copy()

    unique_user_ids = sorted(prepared["user_id"].unique().tolist())
    unique_isbns = sorted(prepared["isbn"].unique().tolist())

    user_to_idx = {str(user_id): idx for idx, user_id in enumerate(unique_user_ids)}
    isbn_to_idx = {isbn: idx for idx, isbn in enumerate(unique_isbns)}

    prepared["user_idx"] = prepared["user_id"].astype(str).map(user_to_idx)
    prepared["item_idx"] = prepared["isbn"].map(isbn_to_idx)
    return prepared, user_to_idx, isbn_to_idx


def split_ratings(
    ratings: pd.DataFrame,
    test_size: float = DEFAULT_PARAMS["test_size"],
    random_state: int = DEFAULT_PARAMS["random_state"],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(
        ratings,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def dataframe_to_dataset(frame: pd.DataFrame) -> TensorDataset:
    return TensorDataset(
        torch.tensor(frame["user_idx"].values, dtype=torch.long),
        torch.tensor(frame["item_idx"].values, dtype=torch.long),
        torch.tensor(frame["rating"].values, dtype=torch.float32),
    )


def build_dataloaders(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = DEFAULT_PARAMS["batch_size"],
) -> tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(
        dataframe_to_dataset(train_df),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        dataframe_to_dataset(test_df),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, test_loader


def train_model(
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_users: int,
    num_items: int,
    num_factors: int = DEFAULT_PARAMS["num_factors"],
    lr: float = DEFAULT_PARAMS["lr"],
    weight_decay: float = DEFAULT_PARAMS["weight_decay"],
    epochs: int = DEFAULT_PARAMS["epochs"],
) -> tuple[FactorizationModel, dict[str, list[float]]]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FactorizationModel(num_users=num_users, num_items=num_items, num_factors=num_factors).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    history = {"train_loss": [], "test_loss": []}

    for _ in range(epochs):
        model.train()
        train_loss = 0.0
        for user_idx, item_idx, ratings in train_loader:
            user_idx = user_idx.to(device)
            item_idx = item_idx.to(device)
            ratings = ratings.to(device)

            optimizer.zero_grad()
            predictions = model(user_idx, item_idx)
            loss = loss_fn(predictions, ratings)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for user_idx, item_idx, ratings in test_loader:
                user_idx = user_idx.to(device)
                item_idx = item_idx.to(device)
                ratings = ratings.to(device)
                predictions = model(user_idx, item_idx)
                test_loss += loss_fn(predictions, ratings).item()

        history["train_loss"].append(train_loss / max(len(train_loader), 1))
        history["test_loss"].append(test_loss / max(len(test_loader), 1))

    return model, history


def save_training_artifacts(
    model: FactorizationModel,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    user_to_idx: dict[str, int],
    isbn_to_idx: dict[str, int],
    history: dict[str, list[float]],
    num_factors: int,
) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
        },
        ARTIFACTS_DIR / "factorization_model.pt",
    )

    metadata = {
        "model_config": {
            "num_users": len(user_to_idx),
            "num_items": len(isbn_to_idx),
            "num_factors": num_factors,
        },
        "user_to_idx": user_to_idx,
        "isbn_to_idx": isbn_to_idx,
        "idx_to_isbn": {str(idx): isbn for isbn, idx in isbn_to_idx.items()},
        "history": history,
    }
    with (ARTIFACTS_DIR / "metadata.json").open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)

    train_df.to_csv(ARTIFACTS_DIR / "train_split.csv", index=False)
    test_df.to_csv(ARTIFACTS_DIR / "test_split.csv", index=False)


def prepare_training_setup() -> dict[str, object]:
    ratings = load_explicit_ratings()
    indexed_ratings, user_to_idx, isbn_to_idx = build_index_mappings(ratings)
    train_df, test_df = split_ratings(indexed_ratings)
    train_loader, test_loader = build_dataloaders(train_df, test_df)

    return {
        "ratings": indexed_ratings,
        "train_df": train_df,
        "test_df": test_df,
        "train_loader": train_loader,
        "test_loader": test_loader,
        "user_to_idx": user_to_idx,
        "isbn_to_idx": isbn_to_idx,
        "num_users": len(user_to_idx),
        "num_items": len(isbn_to_idx),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the book recommendation model.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_PARAMS["epochs"])
    parser.add_argument("--num-factors", type=int, default=DEFAULT_PARAMS["num_factors"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_PARAMS["batch_size"])
    parser.add_argument("--lr", type=float, default=DEFAULT_PARAMS["lr"])
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_PARAMS["weight_decay"])
    args = parser.parse_args()

    setup = prepare_training_setup()
    train_loader, test_loader = build_dataloaders(
        setup["train_df"],
        setup["test_df"],
        batch_size=args.batch_size,
    )
    model, history = train_model(
        train_loader=train_loader,
        test_loader=test_loader,
        num_users=setup["num_users"],
        num_items=setup["num_items"],
        num_factors=args.num_factors,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
    )
    save_training_artifacts(
        model=model,
        train_df=setup["train_df"],
        test_df=setup["test_df"],
        user_to_idx=setup["user_to_idx"],
        isbn_to_idx=setup["isbn_to_idx"],
        history=history,
        num_factors=args.num_factors,
    )


if __name__ == "__main__":
    main()
