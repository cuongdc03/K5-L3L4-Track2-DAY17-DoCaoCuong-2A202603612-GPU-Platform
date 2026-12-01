"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
There are two separate problems in the code below.
"""
from __future__ import annotations


import hashlib


def shard_key(parcel_id: str) -> str:
    # The depot prefix is skewed (HCM alone is ~45% of parcels), so sharding by depot overloads one
    # worker. The full parcel id (depot-route-sequence) is unique and spreads evenly.
    return parcel_id


def shard_of(key: str, n: int) -> int:
    # Built-in hash() is randomised per process (PYTHONHASHSEED), so spawned workers disagree.
    # A cryptographic digest is identical in every process.
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % n
