"""Кэширование энтальпийных дескрипторов по хешу SMILES.

Позволяет избежать повторных вычислений для одних и тех же молекул.
Использует in-memory словарь с возможностью расширения до Redis (Этап 4).
"""

from __future__ import annotations

import hashlib
from typing import Optional

try:
    from rdkit import Chem
except ImportError:  # pragma: no cover
    Chem = None  # type: ignore

from .descriptors import compute_all_descriptors


def _smiles_hash(smiles: str) -> str:
    """SHA-256 хеш SMILES для ключа кэша."""
    return hashlib.sha256(smiles.encode("utf-8")).hexdigest()


class EnthalpyCache:
    """Кэш энтальпийных дескрипторов и скоров.

    Атрибуты:
        _descriptor_cache: Кэш дескрипторов по ключу (smiles_hash, pocket_hash)
        _score_cache: Кэш скоров по ключу (smiles_hash, pocket_hash, weights_hash)
    """

    def __init__(self, max_size: int = 10_000) -> None:
        self._descriptor_cache: dict[str, dict[str, float]] = {}
        self._score_cache: dict[str, float] = {}
        self._max_size = max_size

    def _evict_if_needed(self, cache: dict) -> None:
        """Удалить самые старые записи при превышении лимита (простой FIFO)."""
        if len(cache) > self._max_size:
            # Удаляем 10% самых старых записей
            keys_to_remove = list(cache.keys())[: len(cache) // 10]
            for key in keys_to_remove:
                del cache[key]

    def get_descriptors(
        self,
        smiles: str,
        pocket_smiles: Optional[str] = None,
        n_confs: int = 10,
    ) -> Optional[dict[str, float]]:
        """Получить дескрипторы из кэша или вычислить и сохранить.

        Args:
            smiles: SMILES-строка лиганда
            pocket_smiles: SMILES-строка белкового кармана (опционально)
            n_confs: Количество конформеров

        Returns:
            Словарь дескрипторов или None при ошибке
        """
        if Chem is None:
            return None

        cache_key = f"{_smiles_hash(smiles)}:{_smiles_hash(pocket_smiles or '')}:{n_confs}"

        if cache_key in self._descriptor_cache:
            return self._descriptor_cache[cache_key]

        try:
            from .descriptors import compute_all_descriptors

            desc = compute_all_descriptors(smiles, pocket_smiles, n_confs)
        except Exception:  # nosec B110
            return None

        self._evict_if_needed(self._descriptor_cache)
        self._descriptor_cache[cache_key] = desc
        return desc

    def get_score(
        self,
        smiles: str,
        pocket_smiles: Optional[str] = None,
        n_confs: int = 10,
        weights: Optional[dict[str, float]] = None,
    ) -> Optional[float]:
        """Получить энтальпийный скор из кэша или вычислить и сохранить.

        Args:
            smiles: SMILES-строка лиганда
            pocket_smiles: SMILES-строка белкового кармана (опционально)
            n_confs: Количество конформеров
            weights: Веса для отдельных компонентов

        Returns:
            Скор в диапазоне [0, 1] или None при ошибке
        """
        if Chem is None:
            return None

        weights_str = str(sorted(weights.items())) if weights else "default"
        cache_key = (
            f"{_smiles_hash(smiles)}:{_smiles_hash(pocket_smiles or '')}"
            f":{n_confs}:{weights_str}"
        )

        if cache_key in self._score_cache:
            return self._score_cache[cache_key]

        try:
            from .scorer import enthalpy_score

            score = enthalpy_score(smiles, pocket_smiles, n_confs, weights)
        except Exception:  # nosec B110
            return None

        self._evict_if_needed(self._score_cache)
        self._score_cache[cache_key] = score
        return score

    def clear(self) -> None:
        """Очистить все кэши."""
        self._descriptor_cache.clear()
        self._score_cache.clear()

    def stats(self) -> dict[str, int]:
        """Вернуть статистику кэша."""
        return {
            "descriptor_cache_size": len(self._descriptor_cache),
            "score_cache_size": len(self._score_cache),
            "max_size": self._max_size,
        }


# Глобальный экземпляр кэша (используется по умолчанию)
default_cache = EnthalpyCache()
