"""Task 2: Skytrax validation split; the test split must never change."""
import pandas as pd

from smm.labelled import add_validation_split, check_splits, prepare_skytrax


def _raw(n=400):
    rows = [{"airline_name": "emirates", "link": "/airline-reviews/emirates", "author": f"a{i}",
             "date": f"2015-01-{i % 28 + 1:02d}", "content": f"Review text number {i} about the flight",
             "cabin_flown": "Economy", "author_country": "UK", "overall_rating": (i % 10) + 1,
             "recommended": int(i % 10 >= 6), "seat_comfort_rating": 3, "cabin_staff_rating": 4,
             "food_beverages_rating": 2, "inflight_entertainment_rating": 5, "value_money_rating": 3}
            for i in range(n)]
    # same author, same day, two different reviews (outbound + return): same review_group
    rows.append({**rows[0], "content": "The return flight was also fine"})
    return pd.DataFrame(rows)


def test_ids_unique_and_same_day_reviews_share_a_group_and_split():
    df = prepare_skytrax(_raw())
    assert df["id"].is_unique
    pair = df[df["review_group"] == df.loc[0, "review_group"]]
    assert len(pair) == 2 and pair["split"].nunique() == 1


def test_validation_comes_from_train_only_and_test_is_unchanged():
    before = prepare_skytrax(_raw())
    after = add_validation_split(before)
    assert after.loc[before["split"] == "test", "split"].eq("test").all()
    assert (after["split"] == "test").sum() == (before["split"] == "test").sum()
    assert set(before.loc[after["split"] == "val", "split"]) == {"train"}
    assert check_splits(after) == {"ids_in_two_splits": 0, "duplicate_ids": 0,
                                   "texts_in_two_splits": 0, "groups_in_two_splits": 0}


def test_validation_is_stratified_and_about_15_percent():
    df = add_validation_split(prepare_skytrax(_raw()))
    n_train_before = (df["split"] != "test").sum()
    assert abs((df["split"] == "val").sum() / n_train_before - 0.15) < 0.02
    share = pd.crosstab(df["split"], df["label"], normalize="index")
    assert (share.loc["val"] - share.loc["train"]).abs().max() < 0.05


def test_validation_is_reproducible_and_order_independent():
    df = prepare_skytrax(_raw())
    a = add_validation_split(df).set_index("id")["split"]
    b = add_validation_split(df.sample(frac=1, random_state=1)).set_index("id")["split"]
    assert a.sort_index().equals(b.sort_index())
    c = add_validation_split(df, seed=7).set_index("id")["split"]
    assert not a.sort_index().equals(c.sort_index())        # the seed really is used


def test_check_splits_finds_text_in_two_splits():
    df = pd.DataFrame({"id": ["1", "2"], "text_clean": ["Great crew!", "great crew"],
                       "split": ["train", "test"]})
    assert check_splits(df)["texts_in_two_splits"] == 1
