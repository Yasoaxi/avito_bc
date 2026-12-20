import pandas as pd
import numpy as np
from catboost import CatBoostRanker

train = pd.read_csv("train.csv.gz")
test = pd.read_csv("test.csv.gz")
sample = pd.read_csv("sample_submission.csv")


for df in [train, test]:


    group = df.groupby("search_id")


    df["price_mean"] = group["price"].transform("mean")
    df["price_median"] = group["price"].transform("median")
    df["price_rank"] = group["price"].rank(pct=True)

    df["price_ratio"] = df["price"] / (df["price_median"] + 1)

    df["pctr_mean"] = group["pctr"].transform("mean")
    df["pctr_max"] = group["pctr"].transform("max")
    df["pctr_std"] = group["pctr"].transform("std")
    df["pctr_rank"] = group["pctr"].rank(pct=True)

    df["pctr_diff"] = df["pctr"] - df["pctr_mean"]

    df["pctr_z"] = df["pctr_diff"] / (df["pctr_std"] + 0.0001)

    df["age_rank"] = group["item_age_days"].rank(pct=True)


    df["count"] = group["item_id"].transform("count")


    df["price_diff"] = df["price_vs_user_logcat_median_7d"].abs()

    df["price_diff_rank"] = group["price_diff"].rank(pct=True)


    items = df.groupby(["day", "item_id"])

    df["item_count"] = items["item_id"].transform("count")
    df["item_pctr_mean"] = items["pctr"].transform("mean")
    df["item_pctr_diff"] = df["pctr"] - df["item_pctr_mean"]


    df["pctr_group"] = (df["pctr"] > 0.18).astype(int)

    df["pctr_side"] = df.groupby(
        ["search_id", "pctr_group"]
    )["pctr"].rank(pct=True)

    # Обрабатываем текст
    df["query"] = df["query"].fillna("").str.lower()
    df["title"] = df["title"].fillna("").str.lower()

    df["query_len"] = df["query"].str.len()
    df["title_len"] = df["title"].str.len()


    df["title_words"] = df["title"].str.split().str.len()

    matches = []

    for query, title in zip(df["query"], df["title"]):

        query_words = set(query.split())
        title_words = set(title.split())

        common = query_words & title_words

        match = len(common) / max(len(query_words), 1)

        matches.append(match)

    df["match"] = matches

    # Отклонение совпадения от среднего по выдаче
    df["match_diff"] = df["match"] - group["match"].transform("mean")



features = train.drop(columns=[
    "search_id",
    "item_id",
    "day",
    "query",
    "title",
    "target"
]).columns.tolist()


train = train[
    train.groupby("search_id")["target"].transform("max") > 0
]


train = train.sort_values("search_id")


X_train = train[features]
y_train = train["target"]

X_test = test[features]


model = CatBoostRanker(
    iterations=180,
    depth=7,
    learning_rate=0.13,
    loss_function="QuerySoftMax",
    l2_leaf_reg=2,
    random_seed=51,
    verbose=20
)


model.fit(
    X_train,
    y_train,
    group_id=train["search_id"]
)


pred = model.predict(X_test)

test["score"] = pred

submission = sample[["search_id", "item_id"]].merge(
    test[["search_id", "item_id", "score"]],
    on=["search_id", "item_id"],
    how="left",
    validate="one_to_one"
)

print(submission.head())
print(submission.shape)
print(submission.isna().sum())

assert len(submission) == len(test)
assert np.isfinite(submission["score"]).all()


submission.to_csv("submission.csv", index=False)
