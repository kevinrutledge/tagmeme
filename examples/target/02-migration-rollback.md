The schema migration failed on row 481920. Because `orders.currency` still allowed nulls from an earlier backfill, PostgreSQL 16 rejected the `NOT NULL` constraint. We rolled back in 40 seconds.

Next, we ran a chunked update in batches of 5000 rows so replication lag stayed under 120 ms. The second attempt finished cleanly.
