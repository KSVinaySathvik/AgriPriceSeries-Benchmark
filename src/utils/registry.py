from __future__ import annotations

from collections.abc import Callable, Iterable


class Registry:
    def __init__(self, name: str):
        self.name = name
        self._items: dict[str, object] = {}

    def register(self, key: str) -> Callable:
        def decorator(obj):
            if key in self._items:
                raise KeyError(f"{self.name} registry already contains '{key}'")
            self._items[key] = obj
            return obj

        return decorator

    def get(self, key: str):
        return self._items[key]

    def __getitem__(self, key: str):
        return self._items[key]

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def keys(self) -> Iterable[str]:
        return self._items.keys()

    def items(self):
        return self._items.items()

    def values(self):
        return self._items.values()

    def as_dict(self) -> dict[str, object]:
        return dict(self._items)

