Read the flamegraph before touching the compiler flags. On `aarch64`, 62% of CPU time went to JSON parsing inside `ingest_batch`. Although the network pool had 16 idle connections, one parser thread bottlenecked the entire pipeline.

Switching to streaming chunks cut wall time from 11.4 seconds to 2.9 seconds.
