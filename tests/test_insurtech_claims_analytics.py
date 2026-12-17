"""Suíte de testes unitários e validação atuarial ClaimShield Analytics."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline_insurtech_claims_analytics import (
    DEFAULT_DATASET_PATH,
    InsurTechConfig,
    answer_business_questions,
    build_insurtech_dataset,
    classify_fraud_risk_tier,
    classify_fraud_risk_tiers,
    classify_loss_ratio_tier,
    classify_loss_ratio_tiers,
    compute_executive_kpis,
    export_visual_reports,
    load_or_generate_dataset,
    responder_pergunta_1,
    responder_pergunta_2,
    simulate_shield_plan,
    summarize_kpis,
)


def test_config_defaults_and_immutability() -> None:
    """Garante imutabilidade da configuração padrão do Plano Shield."""
    cfg = InsurTechConfig()
    assert cfg.cost_antifraud_cluster_rs == 9500.0
    assert cfg.cost_ubi_telemetry_cluster_rs == 16500.0
    assert cfg.cost_audited_network_cluster_rs == 8500.0
    with pytest.raises(AttributeError):
        cfg.fraud_capture_high = 0.90  # type: ignore[misc]


def test_scalar_and_vectorized_tier_classifiers() -> None:
    """Verifica paridade entre classificadores escalares e vetorizados."""
    lr_values = [45.0, 59.9, 60.0, 75.0, 75.1, 102.0]
    siu_values = [12.0, 34.9, 35.0, 65.0, 65.1, 90.0]

    assert [classify_loss_ratio_tier(v) for v in lr_values] == list(
        classify_loss_ratio_tiers(np.array(lr_values))
    )
    assert [classify_fraud_risk_tier(v) for v in siu_values] == list(
        classify_fraud_risk_tiers(np.array(siu_values))
    )


def test_build_vectorized_dataset_integrity() -> None:
    """Valida geração determinística, schema completo e zero nulos."""
    df_a = build_insurtech_dataset(total_clusters=120, seed=42)
    df_b = build_insurtech_dataset(total_clusters=120, seed=42)

    assert df_a.shape == (120, 20)
    assert df_a.isna().sum().sum() == 0
    pd.testing.assert_frame_equal(df_a, df_b)
    assert (df_a["combined_ratio_pct"] >= df_a["loss_ratio_pct"]).all()


def test_calibrated_csv_identities_and_totals() -> None:
    """Valida consistência matemática e identidades SUSEP no CSV calibrado."""
    assert DEFAULT_DATASET_PATH.exists()
    df = load_or_generate_dataset(DEFAULT_DATASET_PATH)

    assert df.shape == (500, 20)
    assert df.isna().sum().sum() == 0

    dreno_diff = (
        df["dreno_atuarial_total_rs"]
        - (df["vazamento_fraude_anual_rs"] + df["custo_oficina_excedente_rs"])
    ).abs().max()
    cr_diff = (
        df["combined_ratio_pct"]
        - (df["loss_ratio_pct"] + df["despesa_comercial_admin_pct"]).round(1)
    ).abs().max()
    assert dreno_diff == 0
    assert cr_diff <= 0.1


def test_compute_executive_kpis_weighted_susep() -> None:
    """Valida KPIs ponderados por prêmio ganho na carteira calibrada."""
    df = load_or_generate_dataset(DEFAULT_DATASET_PATH)
    kpis = compute_executive_kpis(df)
    summary = summarize_kpis(df)

    assert kpis["total_clusters"] == 500.0
    assert kpis["apolices_ativas"] == 66297.0
    assert kpis["premio_ganho_total_rs"] == 261280735.0
    assert kpis["loss_ratio_medio_pct"] == 73.5
    assert kpis["combined_ratio_medio_pct"] == 100.2
    assert summary.dreno_atuarial_total_rs == 30126531.0


def test_simulate_shield_plan_vectorized_metrics() -> None:
    """Valida economia total, ROI, payback e novo Combined Ratio SUSEP."""
    df = load_or_generate_dataset(DEFAULT_DATASET_PATH)
    plan = simulate_shield_plan(df)

    assert int(plan["clusters_impactados"]) == 457
    assert plan["loss_ratio_projetado_pct"] == 63.5
    assert plan["combined_ratio_projetado_pct"] == 90.2
    assert plan["payback_meses"] == 5.6
    assert plan["roi_ano1_multiplo"] == 2.15
    assert plan["ganho_liquido_ano1_rs"] > 13_900_000.0


def test_question_1_weighted_portfolios() -> None:
    """Confirma que Motocicletas e Frota Comercial operam acima de 100% CR."""
    df = load_or_generate_dataset(DEFAULT_DATASET_PATH)
    q1 = responder_pergunta_1(df)

    assert list(q1["carteira"])[0] == "Motocicletas & Delivery Urbano"
    assert q1.loc[0, "combined_ratio_pct"] == 123.3
    assert q1.loc[1, "combined_ratio_pct"] == 104.5
    assert (q1["dreno_atuarial_rs"].sum()) == 30126531


def test_question_2_ubi_telemetry_and_int_bool_safety() -> None:
    """Confirma efeito protetivo da Telemetria UBI sem bug de inversão ~int."""
    df = load_or_generate_dataset(DEFAULT_DATASET_PATH)
    q2 = responder_pergunta_2(df)

    assert len(q2) == 2
    sem_ubi = q2.loc[~q2["possui_ubi_bool"]].iloc[0]
    com_ubi = q2.loc[q2["possui_ubi_bool"]].iloc[0]

    assert int(sem_ubi["clusters"]) == 320
    assert int(com_ubi["clusters"]) == 180
    assert sem_ubi["loss_ratio_pct"] > com_ubi["loss_ratio_pct"] + 20.0
    assert sem_ubi["combined_ratio_pct"] > 100.0
    assert com_ubi["combined_ratio_pct"] < 90.0


def test_answer_business_questions_structure() -> None:
    """Verifica retorno estruturado consolidado das 3 perguntas executivas."""
    df = build_insurtech_dataset(total_clusters=60, seed=7)
    answers = answer_business_questions(df)

    assert set(answers.keys()) == {
        "pergunta_1_carteiras",
        "pergunta_2_telemetria_ubi",
        "pergunta_3_plano_blindagem",
    }
    assert isinstance(answers["pergunta_1_carteiras"], pd.DataFrame)
    assert isinstance(answers["pergunta_2_telemetria_ubi"], pd.DataFrame)
    assert isinstance(answers["pergunta_3_plano_blindagem"], dict)


def test_export_visual_reports_creates_artifacts(tmp_path: Path) -> None:
    """Valida geração dos gráficos PNG 300 DPI e dashboard HTML Plotly."""
    df = load_or_generate_dataset(DEFAULT_DATASET_PATH)
    artifacts = export_visual_reports(df, output_dir=tmp_path)

    for key in (
        "combined_ratio_chart",
        "telemetria_ubi_chart",
        "matriz_siu_html",
    ):
        artifact_path = artifacts[key]
        assert artifact_path.exists()
        assert artifact_path.stat().st_size > 10_000
