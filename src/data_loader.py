import pandas as pd


REQUIRED_COLUMNS = {"page_id", "document_id", "transcription", "text_type"}


def load_transcriptions(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df


def split_by_document(df: pd.DataFrame, seed: int = 42,
                      train_frac: float = 0.30, val_frac: float = 0.125):
    """Разбиение по document_id. Возвращает train, val, test."""
    docs = df["document_id"].dropna().unique()
    rng = pd.Series(docs).sample(frac=1.0, random_state=seed).values
    n = len(rng)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_docs = set(rng[:n_train])
    val_docs = set(rng[n_train:n_train + n_val])
    test_docs = set(rng[n_train + n_val:])

    return (
        df[df["document_id"].isin(train_docs)].copy(),
        df[df["document_id"].isin(val_docs)].copy(),
        df[df["document_id"].isin(test_docs)].copy(),
    )
