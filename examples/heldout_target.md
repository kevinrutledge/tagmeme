Measure the baseline before tuning batch size. When we doubled `prefetch_count` from 32 to 64 on RabbitMQ, throughput rose 8%, yet worker RSS jumped from 410 MB to 1.2 GB and triggered OOM kills.

Setting `prefetch_count` to 24 kept RSS below 520 MB and stayed within 2% of peak throughput.
