Three flaky tests blocked `main` all morning. Each failure traced back to a shared SQLite file in `/tmp/cache.db` where parallel workers collided on WAL checkpoints. Moving fixtures to `tmp_path` removed the race.

After 50 consecutive runs on CI, zero failures appeared.
