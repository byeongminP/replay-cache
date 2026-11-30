"""Not thread-safe: CacheEngine holds the single lock. No OrderedDict or lru_cache (the architecture test scans for both)."""

from __future__ import annotations

from typing import Any, Optional

from .models import CacheEntry


class Node:
    def __init__(self, key: str, value: Any) -> None:
        self.key = key
        self.value = value
        self.prev: Optional[Node] = None
        self.next: Optional[Node] = None


class LRUCache:
    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("Capacity must be at least 1")

        self.capacity = capacity
        self.cache: dict[str, Node] = {}

        self.head = Node(None, None)
        self.tail = Node(None, None)
        self.head.next = self.tail
        self.tail.prev = self.head

    def get(self, key: str, now_ms: int) -> CacheEntry | None:
        node = self.cache.get(key)
        if node is None:
            return None

        if node.value.expires_at_ms <= now_ms:
            self.delete(key)
            return None

        self._move_to_head(node)
        return node.value

    def peek(self, key: str, now_ms: int) -> CacheEntry | None:
        """Never mutates: an expired entry stays until deleted, overwritten or evicted."""
        node = self.cache.get(key)
        if node is None or node.value.expires_at_ms <= now_ms:
            return None
        return node.value

    def put(self, entry: CacheEntry) -> list[str]:
        if entry.key in self.cache:
            old_node = self.cache[entry.key]
            old_node.value = entry
            self._move_to_head(old_node)
            return []

        new_node = Node(entry.key, entry)
        self.cache[entry.key] = new_node
        self._add_to_head(new_node)

        evicted_keys = []

        while len(self.cache) > self.capacity:
            lru_node = self.tail.prev
            self._remove_node(lru_node)
            del self.cache[lru_node.key]
            evicted_keys.append(lru_node.key)

        return evicted_keys

    def touch(self, key: str, now_ms: int) -> bool:
        node = self.cache.get(key)
        if node is None or node.value.expires_at_ms <= now_ms:
            return False
        self._move_to_head(node)
        return True

    def delete(self, key: str) -> bool:
        node = self.cache.get(key)
        if node is None:
            return False
        self._remove_node(node)
        del self.cache[key]
        return True

    def entries_lru_to_mru(self) -> list[CacheEntry]:
        entries = []
        node = self.tail.prev
        while node != self.head:
            entries.append(node.value)
            node = node.prev
        return entries

    def __len__(self) -> int:
        return len(self.cache)

    def __contains__(self, key: str) -> bool:
        """No promotion, no expiry check."""
        return key in self.cache

    def check_invariants(self) -> None:
        n = len(self.cache)
        if not 0 <= n <= self.capacity:
            raise AssertionError("Cache size is out of bounds")
        if self.head.prev is not None or self.tail.next is not None:
            raise AssertionError("Sentinels are not properly linked")

        forward: list[str] = []
        node = self.head.next
        while node is not self.tail:
            if node is None or len(forward) >= n:
                raise AssertionError("Forward walk is too long or broken")
            if node.prev is None or node.prev.next is not node or node.next is None or node.next.prev is not node:
                raise AssertionError("List node is not properly linked")
            if self.cache.get(node.key) is not node:
                raise AssertionError("List node is not in the map")
            forward.append(node.key)
            node = node.next
        if len(forward) != n:
            raise AssertionError("Forward walk is not the same length as the cache")

        backward: list[str] = []
        node = self.tail.prev
        while node is not self.head:
            if node is None or len(backward) >= n:
                raise AssertionError("Backward walk is too long or broken")
            backward.append(node.key)
            node = node.prev
        if len(backward) != n:
            raise AssertionError("Backward walk is not the same length as the cache")
        if forward != backward[::-1]:
            raise AssertionError("Forward and backward walks are not the same")

    def _add_to_head(self, node: Node) -> None:
        node.prev = self.head
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node

    def _remove_node(self, node: Node) -> None:
        node.prev.next = node.next
        node.next.prev = node.prev

    def _move_to_head(self, node: Node) -> None:
        self._remove_node(node)
        self._add_to_head(node)
