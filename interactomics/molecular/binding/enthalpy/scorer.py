"""Enthalpy scoring component для REINVENT4-like scoring pipeline.

Реализует интеграцию энтальпийных дескрипторов в multi-objective scoring
с геометрическим средним (аналог конфигураций REINVENT4_scoring_config.toml).

CPU-only, работает на базе модуля descriptors.
"""

from __future__ import annotations

from typing import Optional

try:
    from rdkit import Chem
except ImportError:  # pragma: no cover
    Chem = None  # type: ignore

from .descriptors import compute_all_descriptors


def _sigmoid_double(x: float, low: float, high: float, coef_div: float, coef_si: float, coef_se: float) -> float:
    """Double sigmoid transform (как в REINVENT4 scoring).

    Args:
        x: Входное значение
        low: Нижняя граница
        high: Верхняя граница
        coef_div: Коэффициент деления
        coef_si: Коэффициент сигмоиды для нижней части
        coef_se: Коэффициент сигмоиды для верхней части

    Returns:
        Значение в диапазоне [0, 1]
    """
    import math

    if x < low:
        return 1.0 / (1.0 + math.exp(coef_si * (low - x) / coef_div))
    elif x > high:
        return 1.0 / (1.0 + math.exp(coef_se * (x - high) / coef_div))
    else:
        return 1.0


def _reverse_sigmoid(x: float, high: float, low: float, k: float) -> float:
    """Reverse sigmoid transform.

    Args:
        x: Входное значение
        high: Верхняя граница (хорошее значение)
        low: Нижняя граница (плохое значение)
        k: Коэффициент крутизны

    Returns:
        Значение в диапазоне [0, 1], где 1 = хорошее (x <= low)
    """
    import math

    if x <= low:
        return 1.0
    elif x >= high:
        return 0.0
    else:
        return 1.0 / (1.0 + math.exp(k * (x - (low + high) / 2) / ((high - low) / 4)))


def enthalpy_score(
    smiles: str,
    pocket_smiles: Optional[str] = None,
    n_confs: int = 10,
    weights: Optional[dict[str, float]] = None,
) -> float:
    """Вычислить энтальпийный скор для молекулы.

    Использует геометрическое среднее отдельных скоров по дескрипторам,
    аналогично конфигурации REINVENT4 scoring.

    Args:
        smiles: SMILES-строка лиганда
        pocket_smiles: SMILES-строка белкового кармана (опционально)
        n_confs: Количество конформеров для генерации
        weights: Веса для отдельных компонентов (по умолчанию равные)

    Returns:
        Скор в диапазоне [0, 1], где 1 = лучшая энтальпийная связь
    """
    from .descriptors import compute_all_descriptors

    if Chem is None:
        raise RuntimeError("RDKit не установлен. Установите через 'pixi add rdkit'")

    if weights is None:
        weights = {
            "desolvation_penalty": 0.2,
            "hbond_directionality": 0.2,
            "electrostatic_complementarity": 0.2,
            "ff_vdw_term": 0.1,
            "ff_electrostatic_term": 0.1,
            "ff_torsion_term": 0.1,
            "mol_logp": 0.05,
            "tpsa": 0.05,
        }

    try:
        desc = compute_all_descriptors(smiles, pocket_smiles, n_confs)
    except Exception:  # nosec B110 - возвращаем нулевой скор при ошибке
        return 0.0

    # Индивидуальные скоры (нормализация в [0, 1])
    scores = {}

    # desolvation_penalty: чем ниже штраф, тем лучше (reverse sigmoid)
    scores["desolvation_penalty"] = _reverse_sigmoid(
        desc["desolvation_penalty"], high=5.0, low=0.0, k=1.0
    )

    # hbond_directionality: чем выше, тем лучше (уже в [0, 1])
    scores["hbond_directionality"] = desc["hbond_directionality"]

    # electrostatic_complementarity: чем выше, тем лучше (уже в [0, 1])
    scores["electrostatic_complementarity"] = desc["electrostatic_complementarity"]

    # ff_vdw_term: отрицательная энергия = лучше (blended)
    scores["ff_vdw_term"] = _reverse_sigmoid(
        abs(desc["ff_vdw_term"]), high=50.0, low=0.0, k=0.5
    )

    # ff_electrostatic_term: отрицательная энергия = лучше
    scores["ff_electrostatic_term"] = _reverse_sigmoid(
        abs(desc["ff_electrostatic_term"]), high=50.0, low=0.0, k=0.5
    )

    # ff_torsion_term: меньшая энергия скручивания = лучше (гибкость)
    scores["ff_torsion_term"] = _reverse_sigmoid(
        abs(desc["ff_torsion_term"]), high=30.0, low=0.0, k=0.5
    )

    # mol_logp: оптимальный диапазон 1-3 (double sigmoid)
    scores["mol_logp"] = _sigmoid_double(
        desc["mol_logp"], low=1.0, high=3.0, coef_div=1.0, coef_si=2.0, coef_se=2.0
    )

    # tpsa: оптимальный диапазон 20-90 (double sigmoid)
    scores["tpsa"] = _sigmoid_double(
        desc["tpsa"], low=20.0, high=90.0, coef_div=10.0, coef_si=2.0, coef_se=2.0
    )

    # Геометрическое среднее взвешенных скоров
    total_weight = sum(weights.values())
    if total_weight == 0:
        return 0.0

    weighted_product = 1.0
    for component, weight in weights.items():
        if component in scores and weight > 0:
            weighted_product *= scores[component] ** (weight / total_weight)

    return weighted_product


def enthalpy_score_batch(
    smiles_list: list[str],
    pocket_smiles: Optional[str] = None,
    n_confs: int = 10,
    weights: Optional[dict[str, float]] = None,
) -> list[float]:
    """Вычислить энтальпийный скор для пакета молекул.

    Args:
        smiles_list: Список SMILES-строк
        pocket_smiles: SMILES-строка белкового кармана (опционально)
        n_confs: Количество конформеров для генерации
        weights: Веса для отдельных компонентов

    Returns:
        Список скоров в том же порядке, что и входные SMILES
    """
    return [
        enthalpy_score(smiles, pocket_smiles, n_confs, weights)
        for smiles in smiles_list
    ]
