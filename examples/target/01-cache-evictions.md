Stop and check the queue depth first. When `redis-02` hit 85% memory during the 14:00 traffic spike, evictions pushed p99 read latency from 4 ms to 92 ms. Because the worker retried immediately without jitter, three shards stalled for 18 seconds.

We capped retries at 3 attempts and added a 250 ms backoff floor. Latency returned to 5 ms.
