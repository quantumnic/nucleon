"""Tests for Q-value calculations."""

from nucleon.fission.qvalue import q_value, q_value_counted, q_value_fusion


def test_u235_fission_qvalue():
    """U-235 + n → Ba-141 + Kr-92 + 3n: Q ≈ 170-180 MeV."""
    Q = q_value(
        [(92, 235), (0, 1)],
        [(56, 141), (36, 92), (0, 1), (0, 1), (0, 1)]
    )
    assert 160 < Q < 190


def test_u235_fission_counted():
    """Same with counted form."""
    Q = q_value_counted(
        [(92, 235, 1), (0, 1, 1)],
        [(56, 141, 1), (36, 92, 1), (0, 1, 3)]
    )
    assert 160 < Q < 190


def test_dt_fusion_qvalue():
    """D-T fusion: Q ≈ 17.6 MeV."""
    Q = q_value_fusion('D-T')
    assert abs(Q - 17.59) < 0.3


def test_dd_a_fusion_qvalue():
    """D-D → He-3 + n: Q ≈ 3.27 MeV."""
    Q = q_value_fusion('D-D_a')
    assert abs(Q - 3.27) < 0.3


def test_dd_b_fusion_qvalue():
    """D-D → T + p: Q ≈ 4.03 MeV."""
    Q = q_value_fusion('D-D_b')
    assert abs(Q - 4.03) < 0.3


def test_dhe3_fusion_qvalue():
    """D-He3 fusion: Q ≈ 18.35 MeV."""
    Q = q_value_fusion('D-He3')
    assert abs(Q - 18.35) < 0.5


def test_fusion_positive_q():
    """All fusion reactions should be exothermic (Q > 0)."""
    for rxn in ['D-T', 'D-D_a', 'D-D_b', 'D-He3']:
        Q = q_value_fusion(rxn)
        assert Q > 0, f"{rxn} should be exothermic"


def test_dt_larger_than_dd():
    """D-T releases more energy than D-D."""
    assert q_value_fusion('D-T') > q_value_fusion('D-D_a')
    assert q_value_fusion('D-T') > q_value_fusion('D-D_b')
