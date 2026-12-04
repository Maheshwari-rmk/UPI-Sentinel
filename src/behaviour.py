


import pandas as pd


def calculate_customer_profiles(df):

    df = df.sort_values("step", kind="stable").copy()
    df = df.reset_index(drop=True)

    # Build one record per customer per hour
    hourly = (
        df.groupby(["nameOrig", "step"], sort=False)
        .agg(
            transactions_this_hour=("amount", "size"),
            hourly_amount_sum=("amount", "sum")
        )
        .reset_index()
    )

    # Ensure each customer's hours are chronological
    hourly = hourly.sort_values(
        ["nameOrig", "step"], kind="stable"
    ).reset_index(drop=True)

    grouped = hourly.groupby("nameOrig", sort=False)

    # Calculate history using PREVIOUS HOURS ONLY
    hourly["previous_transactions"] = (
        grouped["transactions_this_hour"].cumsum()
        - hourly["transactions_this_hour"]
    )

    hourly["previous_amount_sum"] = (
        grouped["hourly_amount_sum"].cumsum()
        - hourly["hourly_amount_sum"]
    )

    hourly["previous_avg_amount"] = (
        hourly["previous_amount_sum"]
        / hourly["previous_transactions"].replace(0, float("nan"))
    )

    # Historical average number of transactions per active hour
    hourly["previous_hourly_avg"] = (
        grouped["transactions_this_hour"]
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    # Current-hour frequency deviation is retained for compatibility,
    # but will NOT be used as an ML prediction feature.
    hourly["frequency_deviation"] = (
        hourly["transactions_this_hour"]
        / hourly["previous_hourly_avg"].replace(0, float("nan"))
    ).fillna(0)

    # Attach historical features to every transaction
    df["_original_order"] = range(len(df))

    df = df.merge(
        hourly,
        on=["nameOrig", "step"],
        how="left",
        sort=False,
        validate="many_to_one"
    )

    df = (
        df.sort_values("_original_order", kind="stable")
        .drop(columns="_original_order")
        .reset_index(drop=True)
    )

    # Compare current transaction with history from previous hours
    df["amount_deviation"] = (
        df["amount"]
        / df["previous_avg_amount"].replace(0, float("nan"))
    ).fillna(0)

    return df
