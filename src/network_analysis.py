"""Step 5: account connections, using only what was known before each payment."""
from collections import defaultdict, deque

import pandas as pd

DAY = pd.Timedelta(days=1)
WEEK = pd.Timedelta(days=7)


def add_network_features(df):
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    incoming = defaultdict(deque)   # account -> (time, sender, amount), last 7 days
    outgoing = defaultdict(deque)   # account -> (time, receiver, amount), last 7 days
    pair_count = defaultdict(int)

    def prune(q, now):
        while q and now - q[0][0] > WEEK:
            q.popleft()
        return q

    rows = []
    for t, s, r, amt in zip(df["timestamp"], df["sender_id"], df["receiver_id"], df["amount"]):
        r_in, r_out = prune(incoming[r], t), prune(outgoing[r], t)
        s_in, s_out = prune(incoming[s], t), prune(outgoing[s], t)

        senders = {x[1] for x in r_in} | {s}
        r_received = sum(x[2] for x in r_in)
        r_sent = sum(x[2] for x in r_out)
        s_recent = [x for x in s_in if t - x[0] <= DAY]
        s_received = sum(x[2] for x in s_recent)

        rows.append({
            "is_trusted_contact": int(pair_count[(s, r)] >= 1),
            "receiver_unique_senders": len(senders),
            "receiver_forward_ratio": min(r_sent / r_received, 2.0) if r_received else 0.0,
            "sender_unique_receivers": len({x[1] for x in s_out} | {r}),
            # sender is passing on money it received from several people in the last day
            "sender_recent_senders": len({x[1] for x in s_recent}),
            "pass_through_ratio": min(amt / s_received, 5.0) if s_received else 0.0,
        })

        pair_count[(s, r)] += 1
        incoming[r].append((t, s, amt))
        outgoing[s].append((t, r, amt))

    return pd.concat([df, pd.DataFrame(rows)], axis=1)
