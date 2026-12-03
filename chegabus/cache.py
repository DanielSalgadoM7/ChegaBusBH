# cache de posições e previsões
from __future__ import annotations

import json
import time


class MemoryCache:
    def __init__(self):
        self._kv: dict = {}
        self._hash: dict[str, dict] = {}

    def set(self, key, value, ttl=None, now=None):
        now = time.time() if now is None else now
        self._kv[key] = (json.dumps(value), None if ttl is None else now + ttl)

    def get(self, key, now=None):
        now = time.time() if now is None else now
        item = self._kv.get(key)
        if not item or (item[1] is not None and item[1] < now):
            return None
        return json.loads(item[0])

    def delete(self, key):
        self._kv.pop(key, None)

    def set_many(self, mapping: dict, ttl=None, now=None):
        for k, v in mapping.items():
            self.set(k, v, ttl, now)

    def hset_many(self, name, mapping: dict):
        self._hash.setdefault(name, {}).update({k: json.dumps(v) for k, v in mapping.items()})

    def hgetall(self, name) -> dict:
        return {k: json.loads(v) for k, v in self._hash.get(name, {}).items()}


class RedisCache:
    def __init__(self, url: str):
        import redis
        self.r = redis.Redis.from_url(url, decode_responses=True)

    def set(self, key, value, ttl=None, now=None):
        self.r.set(key, json.dumps(value), ex=ttl)

    def get(self, key, now=None):
        v = self.r.get(key)
        return None if v is None else json.loads(v)

    def delete(self, key):
        self.r.delete(key)

    def set_many(self, mapping: dict, ttl=None, now=None):
        pipe = self.r.pipeline()
        for k, v in mapping.items():
            pipe.set(k, json.dumps(v), ex=ttl)
        pipe.execute()

    def hset_many(self, name, mapping: dict):
        if mapping:
            self.r.hset(name, mapping={k: json.dumps(v) for k, v in mapping.items()})

    def hgetall(self, name) -> dict:
        return {k: json.loads(v) for k, v in self.r.hgetall(name).items()}


def make_cache(redis_url: str = ""):
    return RedisCache(redis_url) if redis_url else MemoryCache()
