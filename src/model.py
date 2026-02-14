from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge


def build_model(num_features: list[str], cat_features: list[str], alpha: float = 1.0) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ],
        remainder="drop",
    )

    model = Pipeline([
        ("pre", pre),
        ("ridge", Ridge(alpha=alpha)),
    ])
    return model
