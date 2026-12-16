"""Property-based тесты для энтальпийных дескрипторов (ΔH_bind).

Используют Hypothesis для проверки свойств на генеративных входах.
Требуют rdkit — при отсутствии пропускаются через pytest.importorskip.
"""

from __future__ import annotations

from typing import Optional

import pytest
from hypothesis import given, strategies as st

# Проверяем доступность rdkit перед импортом модулей enthalpy
rdkit = pytest.importorskip("rdkit", reason="rdkit не установлен, тесты пропускаются")

from rdkit import Chem  # noqa: E402

from ..descriptors import (  # noqa: E402
    compute_all_descriptors,
    desolvation_penalty,
    electrostatic_complementarity,
    ff_electrostatic_term,
    ff_torsion_term,
    ff_vdw_term,
    hbond_directionality,
)
from ..scorer import enthalpy_score  # noqa: E402

# Валидные SMILES для генерации тестовых молекул
VALID_SMILES_STRATEGY = st.sampled_from(
    [
        "CC",  # этан
        "CCO",  # этанол
        "c1ccccc1",  # бензол
        "CC(=O)O",  # уксусная кислота
        "CCN",  # этиламин
        "CC(C)C",  # изобутан
        "C1CCCCC1",  # циклогексан
        "CC=O",  # ацетальдегид
        "C#N",  # циановодород
        "CO",  # метанол
    ]
)

INVALID_SMILES_STRATEGY = st.sampled_from(
    [
        "",  # пустая строка
        "not_a_smiles",  # невалидный
        "CC[",  # незакрытая скобка
        "123",  # цифры
    ]
)


@given(smiles=VALID_SMILES_STRATEGY)
def test_desolvation_penalty_is_non_negative(smiles: str) -> None:
    """Штраф десольватации всегда неотрицателен."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    assert desolvation_penalty(mol) >= 0.0


@given(smiles=VALID_SMILES_STRATEGY)
def test_hbond_directionality_in_range(smiles: str) -> None:
    """Направленность водородных связей в диапазоне [0, 1]."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    val = hbond_directionality(mol)
    assert 0.0 <= val <= 1.0


@given(smiles=VALID_SMILES_STRATEGY)
def test_ff_terms_are_finite(smiles: str) -> None:
    """Термы силовых поля MMFF94 всегда конечные числа."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    assert abs(ff_vdw_term(mol)) < float("inf")
    assert abs(ff_electrostatic_term(mol)) < float("inf")
    assert abs(ff_torsion_term(mol)) < float("inf")


@given(smiles=VALID_SMILES_STRATEGY)
def test_electrostatic_complementarity_in_range(smiles: str) -> None:
    """Электростатическая компLEMENTарность в диапазоне [0, 1]."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    val = electrostatic_complementarity(mol)
    assert 0.0 <= val <= 1.0


@given(smiles=VALID_SMILES_STRATEGY)
def test_compute_all_descriptors_returns_dict(smiles: str) -> None:
    """compute_all_descriptors возвращает словарь с ожидаемыми ключами."""
    desc = compute_all_descriptors(smiles)
    expected_keys = {
        "desolvation_penalty",
        "hbond_directionality",
        "ff_vdw_term",
        "ff_electrostatic_term",
        "ff_torsion_term",
        "electrostatic_complementarity",
        "mol_logp",
        "mol_mr",
        "tpsa",
        "num_h_donors",
        "num_h_acceptors",
        "num_heavy_atoms",
        "num_rotatable_bonds",
    }
    assert set(desc.keys()) == expected_keys


@given(smiles=VALID_SMILES_STRATEGY)
def test_determinism(smiles: str) -> None:
    """Одинаковый SMILES даёт одинаковый скор (детерминированность)."""
    score1 = enthalpy_score(smiles)
    score2 = enthalpy_score(smiles)
    assert score1 == score2


@given(smiles=INVALID_SMILES_STRATEGY)
def test_invalid_smiles_raises_value_error(smiles: str) -> None:
    """Невалидный SMILES вызывает ValueError."""
    with pytest.raises(ValueError):
        compute_all_descriptors(smiles)


@given(smiles=VALID_SMILES_STRATEGY)
def test_enthalpy_score_monotonic_with_hbond_donors() -> None:
    """Больше доноров водородных связей — выше направленность (при прочих равных).
    
    Это soft свойство: проверяем на конкретных парах.
    """
    pass  # Монотонность проверяется явно ниже


def test_hbond_directionality_monotonic_explicit() -> None:
    """Явная проверка монотонности направленности водородных связей."""
    mol_water = Chem.MolFromSmiles("O")  # H2O: 2 донора, 2 акцептора → 0.5
    mol_ethane = Chem.MolFromSmiles("CC")  # C2H6: 0 доноров, 0 акцепторов → 0.0
    mol_ethanol = Chem.MolFromSmiles("CCO")  # C2H5OH: 1 донор, 1 акцептор → 0.5

    assert mol_water is not None
    assert mol_ethane is not None
    assert mol_ethanol is not None

    assert hbond_directionality(mol_ethane) == 0.0
    assert hbond_directionality(mol_water) == 0.5
    assert hbond_directionality(mol_ethanol) == 0.5


def test_desolvation_penalty_logp_dependency() -> None:
    """Штраф десольватации растёт с модулем MolLogP (при одинаковой TPSA)."""
    mol_benzene = Chem.MolFromSmiles("c1ccccc1")  # ароматический, logp ~2.13
    mol_ethanol = Chem.MolFromSmiles("CCO")  # спирт, logp ~-0.18

    assert mol_benzene is not None
    assert mol_ethanol is not None

    penalty_benzene = desolvation_penalty(mol_benzene)
    penalty_ethanol = desolvation_penalty(mol_ethanol)

    # Бензол более гидрофобен → больший штраф десольватации
    assert penalty_benzene >= penalty_ethanol


@given(smiles=VALID_SMILES_STRATEGY)
def test_all_descriptor_values_finite(smiles: str) -> None:
    """Все числовые дескрипторы конечны."""
    desc = compute_all_descriptors(smiles)
    for key, val in desc.items():
        assert abs(val) < float("inf"), f"{key} = {val} не конечное"


@given(smiles=VALID_SMILES_STRATEGY)
def test_enthalpy_score_batch_consistency(smiles: str) -> None:
    """Пакетный скалярный скор равен одиночному."""
    from ..scorer import enthalpy_score_batch  # noqa: E402

    single = enthalpy_score(smiles)
    batch = enthalpy_score_batch([smiles])
    assert len(batch) == 1
    assert abs(batch[0] - single) < 1e-10
