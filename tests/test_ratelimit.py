from askudit.ratelimit import RateLimiter


def test_token_bucket_burst_then_refill():
    now = [0.0]
    rl = RateLimiter(per_minute=60, burst=3, clock=lambda: now[0])
    assert all(rl.check("ip")[0] for _ in range(3))
    ok, retry = rl.check("ip")
    assert not ok and 0 < retry <= 1.0
    now[0] += 1.0  # 1 token/sec
    assert rl.check("ip")[0]
    assert rl.check("other")[0]  # buckets are per key


def test_lru_eviction_bounds_memory():
    rl = RateLimiter(per_minute=60, burst=1, max_keys=10)
    for i in range(50):
        rl.check(f"k{i}")
    assert len(rl._buckets) == 10
