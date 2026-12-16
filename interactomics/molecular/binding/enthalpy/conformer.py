"""Генерация 3D-конформеров через RDKit (CPU-only).

Использует ETKDGv3 для генерации начальных конформеров и MMFF94 для минимизации energy.
Кэширование по hash SMILES для дедупликации вычислений.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Optional

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ImportError:  # pragma: no cover - rdkit может быть не установлен в тестовом окружении
    Chem = None  # type: ignore
    AllChem = None  # type: ignore


def _smiles_hash(smiles: str) -> str:
    """SHA-256 хеш SMILES для кэширования."""
    return hashlib.sha256(smiles.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1024)
def generate_conformers_cached(
    smiles: str, n_confs: int = 10, random_seed: int = 42
) -> Optional[list[Chem.Mol]]:
    """Генерировать 3D-конформеры с кэшированием по SMILES.

    Args:
        smiles: SMILES-строка молекулы
        n_confs: Количество конформеров для генерации
        random_seed: Зерно случайности для воспроизводимости

    Returns:
        Список RDKit Mol объектов с 3D-координатами или None при ошибке

    Raises:
        ValueError: Если SMILES невалиден
        RuntimeError: Если rdkit не установлен
    """
    if Chem is None or AllChem is None:
        raise RuntimeError("RDKit не установлен. Установите через 'pixi add rdkit'")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Некорректный SMILES: {smiles}")

    # Добавляем явные водороды для корректной генерации конформеров
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    params.numThreads = 1  # Детерминированно на CPU

    conf_ids = AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params)
    if not conf_ids:
        return None

    # Минимизация энергии MMFF94 для каждого конформера
    for conf_id in conf_ids:
        try:
            AllChem.MMFFOptimizeMolecule(mol, confId=conf_id, maxIters=200)
        except Exception:  # nosec B110 - продолжаем даже если одна минимизация не удалась
            pass

    return [mol]  # Возвращаем mol с всеми сгенерированными конформами


def get_best_conformer(
    smiles: str, n_confs: int = 10, random_seed: int = 42
) -> Optional[Chem.Mol]:
    """Вернуть конформер с наименьшей энергией MMFF94.

    Args:
        smiles: SMILES-строка молекулы
        n_confs: Количество конформеров для генерации и сравнения
        random_seed: Зерно случайности

    Returns:
        RDKit Mol с одним наилучшим конформером или None
    """
    mol_with_confs = generate_conformers_cached(smiles, n_confs, random_seed)
    if mol_with_confs is None:
        return None

    mol = mol_with_confs[0]
    if mol.GetNumConformers() == 0:
        return None

    # Вычисляем энергии для всех конформеров
    energies = []
    for conf_id in range(mol.GetNumConformers()):
        try:
            props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=conf_id)
            energy = ff.CalcEnergy()
            energies.append((energy, conf_id))
        except Exception:  # nosec B110
            energies.append((float("inf"), conf_id))

    if not energies:
        return None

    # Выбираем конформер с минимальной энергией
    best_conf_id = min(energies, key=lambda x: x[0])[1]

    # Создаём новый mol с одним конформером
    best_mol = Chem.Mol(mol)
    best_mol.RemoveAllConformers()
    best_conf = mol.GetConformer(best_conf_id)
    best_mol.AddConformer(best_conf, assignId=True)

    return best_mol
