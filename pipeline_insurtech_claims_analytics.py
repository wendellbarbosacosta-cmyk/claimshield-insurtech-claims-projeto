"""Pipeline de Analytics Atuarial & Sinistralidade Auto/Frotas (ClaimShield).

Segmento: InsurTech & Seguros Automotivos / Frotas (SUSEP & SIU Antifraude).

Regras de Negócio Atuariais Implementadas:
    1. Loss Ratio (Sinistralidade) = Sinistros Ocorridos / Prêmio Ganho:
       - Saudável (< 60%)
       - Atenção (60% - 75%)
       - Sinistralidade Crítica (> 75%)
    2. Combined Ratio (Índice Combinado SUSEP):
       - Combined Ratio = Loss Ratio (%) + Despesa Comercial & Admin (%).
       - Valores > 100% indicam prejuízo técnico de subscrição.
    3. Score de Fraude SIU (Special Investigations Unit, 0 a 100):
       - Baixo Risco (< 35)
       - Suspeita Moderada (35 - 65)
       - Alerta SIU (> 65)
    4. Dreno Atuarial Evitável:
       - Soma do Vazamento por Fraude SIU + Custo Excedente de Oficinas
         fora da Rede Referenciada auditada.

Conformidade: PEP 8 (máx. 79 caracteres por linha, tipagem e docstrings).
"""

from __future__ import annotations

import io
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
elif isinstance(getattr(sys.stdout, "buffer", None), io.BufferedWriter):
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace"
    )

OUTPUT_DIR = Path("relatorios_insurtech_claims")
DEFAULT_DATASET_PATH = Path("dataset_insurtech_sinistralidade_clusters.csv")
DATASET_SEED = 42
TOTAL_CLUSTERS = 500

COST_ANTIFRAUD_CLUSTER_RS = 9500.0
COST_UBI_TELEMETRY_CLUSTER_RS = 16500.0
COST_AUDITED_NETWORK_CLUSTER_RS = 8500.0

HEAVY_FLEET_PORTFOLIOS = (
    "Motocicletas & Delivery Urbano",
    "Frota Comercial & Utilitários",
)


@dataclass(frozen=True)
class InsurTechConfig:
    """Parâmetros de custo, elegibilidade e captura do Plano de Blindagem."""

    cost_antifraud_cluster_rs: float = COST_ANTIFRAUD_CLUSTER_RS
    cost_ubi_telemetry_cluster_rs: float = COST_UBI_TELEMETRY_CLUSTER_RS
    cost_audited_network_cluster_rs: float = COST_AUDITED_NETWORK_CLUSTER_RS
    fraud_siu_min_score: float = 35.0
    fraud_siu_high_score: float = 65.0
    fraud_capture_moderate: float = 0.34
    fraud_capture_high: float = 0.66
    ubi_loss_ratio_trigger_pct: float = 60.0
    ubi_reduction_heavy: float = 0.095
    ubi_reduction_light: float = 0.072
    audited_network_min_pct: float = 75.0
    audited_network_capture: float = 0.62


@dataclass(frozen=True)
class InsurTechKpiSummary:
    """Resumo executivo estruturado dos indicadores atuariais."""

    total_clusters: int
    apolices_ativas: int
    premio_ganho_total_rs: float
    sinistros_total_rs: float
    loss_ratio_medio_pct: float
    despesa_media_pct: float
    combined_ratio_medio_pct: float
    resultado_subscricao_rs: float
    vazamento_fraude_total_rs: float
    custo_oficina_excedente_rs: float
    dreno_atuarial_total_rs: float
    sla_medio_dias: float


def classify_loss_ratio_tier(loss_ratio_pct: float) -> str:
    """Classifica o cluster atuarial segundo limiares SUSEP de Loss Ratio."""
    if loss_ratio_pct < 60.0:
        return "Saudável (< 60%)"
    if loss_ratio_pct <= 75.0:
        return "Atenção (60% - 75%)"
    return "Sinistralidade Crítica (> 75%)"


def classify_loss_ratio_tiers(loss_ratios: pd.Series | np.ndarray) -> np.ndarray:
    """Classificação vetorizada de faixas SUSEP de Loss Ratio."""
    values = np.asarray(loss_ratios, dtype=float)
    return np.select(
        [values < 60.0, values <= 75.0],
        ["Saudável (< 60%)", "Atenção (60% - 75%)"],
        default="Sinistralidade Crítica (> 75%)",
    )


def classify_fraud_risk_tier(fraud_score: float) -> str:
    """Classifica a propensão a fraude de sinistros para triagem SIU."""
    if fraud_score < 35.0:
        return "Baixo Risco (< 35)"
    if fraud_score <= 65.0:
        return "Suspeita Moderada (35 - 65)"
    return "Alerta SIU (> 65)"


def classify_fraud_risk_tiers(fraud_scores: pd.Series | np.ndarray) -> np.ndarray:
    """Classificação vetorizada de risco de fraude para triagem SIU."""
    values = np.asarray(fraud_scores, dtype=float)
    return np.select(
        [values < 35.0, values <= 65.0],
        ["Baixo Risco (< 35)", "Suspeita Moderada (35 - 65)"],
        default="Alerta SIU (> 65)",
    )


def build_insurtech_dataset(
    total_clusters: int = TOTAL_CLUSTERS,
    seed: int = DATASET_SEED,
) -> pd.DataFrame:
    """Gera base determinística vetorizada de clusters de apólices/sinistros."""
    rng = np.random.default_rng(seed)

    reg_names = np.array(
        [
            "Grande São Paulo (SP)",
            "Rio de Janeiro Metropolitano (RJ)",
            "Minas Gerais & Interior SP (MG/SP)",
            "Sul — Curitiba & Porto Alegre (PR/RS)",
            "Nordeste Capitais (BA/PE/CE)",
        ]
    )
    reg_probs = np.array([0.30, 0.22, 0.19, 0.15, 0.14])
    reg_lr_adj = np.array([4.8, 11.2, -4.2, -6.5, 2.6])
    reg_siu_adj = np.array([8.5, 14.5, -5.5, -8.0, 4.0])
    reg_cost_mult = np.array([1.12, 1.24, 0.88, 0.84, 1.05])

    cart_names = np.array(
        [
            "Auto Passeio Popular & Hatch",
            "SUV & Premium",
            "Frota Comercial & Utilitários",
            "Motocicletas & Delivery Urbano",
        ]
    )
    cart_probs = np.array([0.34, 0.24, 0.23, 0.19])
    cart_premio_unit = np.array([2850.0, 6400.0, 5100.0, 1950.0])
    cart_lr_base = np.array([64.5, 69.0, 74.5, 83.2])
    cart_siu_base = np.array([41.0, 46.0, 52.0, 63.0])
    cart_ubi_prob = np.array([0.26, 0.44, 0.35, 0.14])
    cart_freq_base = np.array([13.8, 12.2, 21.5, 28.4])

    can_names = np.array(
        [
            "Corretora Tradicional",
            "Banco / Concessionária",
            "Digital Direto & InsurTech",
        ]
    )
    can_probs = np.array([0.46, 0.31, 0.23])
    can_desp_base = np.array([26.8, 30.4, 19.6])
    can_rede_base = np.array([54.0, 62.0, 77.0])
    can_sla_base = np.array([14.5, 12.2, 7.4])

    reg_idx = rng.choice(len(reg_names), size=total_clusters, p=reg_probs)
    cart_idx = rng.choice(len(cart_names), size=total_clusters, p=cart_probs)
    can_idx = rng.choice(len(can_names), size=total_clusters, p=can_probs)

    cart_sel = cart_names[cart_idx]
    can_sel = can_names[can_idx]

    apolices_raw = np.select(
        [
            cart_sel == "Frota Comercial & Utilitários",
            cart_sel == "Motocicletas & Delivery Urbano",
        ],
        [
            45.0 + rng.random(total_clusters) * 145.0,
            70.0 + rng.random(total_clusters) * 180.0,
        ],
        default=55.0 + rng.random(total_clusters) * 155.0,
    )
    apolices = np.rint(apolices_raw).astype(int)

    premio_ganho = np.rint(
        apolices
        * cart_premio_unit[cart_idx]
        * (0.84 + rng.random(total_clusters) * 0.34)
    ).astype(int)

    ubi_bonus = np.where(can_sel == "Digital Direto & InsurTech", 0.22, 0.0)
    possui_ubi = (
        rng.random(total_clusters) < (cart_ubi_prob[cart_idx] + ubi_bonus)
    ).astype(int)
    ubi_bool = possui_ubi.astype(bool)

    rede_ref = np.clip(
        can_rede_base[can_idx]
        + np.where(ubi_bool, 9.0, -4.0)
        + (rng.random(total_clusters) - 0.5) * 32.0,
        24.0,
        96.0,
    )
    score_siu = np.clip(
        cart_siu_base[cart_idx]
        + reg_siu_adj[reg_idx]
        + np.where(ubi_bool, -11.5, 5.5)
        + np.where(rede_ref < 55.0, 7.5, -3.5)
        + (rng.random(total_clusters) - 0.5) * 34.0,
        8.0,
        96.0,
    )
    siu_lr_adj = np.select(
        [score_siu > 65.0, score_siu > 35.0],
        [9.5, 2.5],
        default=-3.2,
    )
    loss_ratio = np.clip(
        cart_lr_base[cart_idx]
        + reg_lr_adj[reg_idx]
        + np.where(ubi_bool, -11.8, 4.2)
        + siu_lr_adj
        + np.where(rede_ref < 55.0, 5.2, -2.4)
        + (rng.random(total_clusters) - 0.5) * 20.0,
        36.5,
        118.5,
    )

    sinistros = np.rint(premio_ganho * (loss_ratio / 100.0)).astype(int)
    despesa_pct = np.clip(
        can_desp_base[can_idx] + (rng.random(total_clusters) - 0.5) * 4.4,
        16.5,
        34.8,
    )
    combined_ratio = np.round(loss_ratio + despesa_pct, 1)

    fraud_share = np.select(
        [score_siu > 65.0, score_siu >= 35.0],
        [
            0.145 + rng.random(total_clusters) * 0.065,
            0.055 + rng.random(total_clusters) * 0.045,
        ],
        default=0.012 + rng.random(total_clusters) * 0.018,
    )
    vazamento_fraude = np.rint(sinistros * fraud_share).astype(int)

    non_ref_gap = np.maximum(0.0, (88.0 - rede_ref) / 100.0)
    custo_oficina = np.rint(
        sinistros
        * non_ref_gap
        * 0.195
        * reg_cost_mult[reg_idx]
        * (0.85 + rng.random(total_clusters) * 0.30)
    ).astype(int)
    dreno_total = vazamento_fraude + custo_oficina

    sla_dias = np.clip(
        can_sla_base[can_idx]
        + np.where(score_siu > 65.0, 5.5, 0.0)
        + np.where(rede_ref < 55.0, 4.2, -1.8)
        + (rng.random(total_clusters) - 0.5) * 5.2,
        3.5,
        28.5,
    )
    freq_sinistro = np.clip(
        cart_freq_base[cart_idx]
        * (loss_ratio / cart_lr_base[cart_idx])
        * (0.88 + rng.random(total_clusters) * 0.24),
        4.5,
        42.0,
    )

    cluster_ids = np.array(
        [f"CLM-{8001 + idx}" for idx in range(total_clusters)]
    )
    lr_rounded = np.round(loss_ratio, 1)
    siu_rounded = np.round(score_siu, 1)

    return pd.DataFrame(
        {
            "id_cluster": cluster_ids,
            "regiao": reg_names[reg_idx],
            "carteira": cart_sel,
            "canal_subscricao": can_sel,
            "apolices_ativas": apolices,
            "premio_ganho_anual_rs": premio_ganho,
            "sinistros_ocorridos_anual_rs": sinistros,
            "loss_ratio_pct": lr_rounded,
            "despesa_comercial_admin_pct": np.round(despesa_pct, 1),
            "combined_ratio_pct": combined_ratio,
            "score_fraude_siu": siu_rounded,
            "vazamento_fraude_anual_rs": vazamento_fraude,
            "custo_oficina_excedente_rs": custo_oficina,
            "dreno_atuarial_total_rs": dreno_total,
            "possui_telemetria_ubi": possui_ubi,
            "rede_referenciada_pct": np.round(rede_ref, 1),
            "tempo_medio_regulacao_dias": np.round(sla_dias, 1),
            "frequencia_sinistro_pct": np.round(freq_sinistro, 1),
            "tier_sinistralidade": classify_loss_ratio_tiers(lr_rounded),
            "tier_fraude_siu": classify_fraud_risk_tiers(siu_rounded),
        }
    )


def load_or_generate_dataset(
    csv_path: Path = DEFAULT_DATASET_PATH,
) -> pd.DataFrame:
    """Carrega a base calibrada existente ou gera uma nova se ausente."""
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = build_insurtech_dataset()
    df["possui_telemetria_ubi"] = df["possui_telemetria_ubi"].astype(int)
    return df


def compute_executive_kpis(df: pd.DataFrame) -> Dict[str, float]:
    """Calcula os KPIs atuariais ponderados consolidados da carteira."""
    premio_total = float(df["premio_ganho_anual_rs"].sum())
    sinistros_total = float(df["sinistros_ocorridos_anual_rs"].sum())
    despesas_rs = float(
        (
            df["premio_ganho_anual_rs"]
            * (df["despesa_comercial_admin_pct"] / 100.0)
        ).sum()
    )

    loss_ratio_medio = (
        (sinistros_total / premio_total) * 100.0 if premio_total > 0 else 0.0
    )
    despesa_media = (
        (despesas_rs / premio_total) * 100.0 if premio_total > 0 else 0.0
    )
    combined_ratio_medio = loss_ratio_medio + despesa_media
    resultado_subscricao = premio_total - sinistros_total - despesas_rs

    return {
        "total_clusters": float(len(df)),
        "apolices_ativas": float(df["apolices_ativas"].sum()),
        "premio_ganho_total_rs": premio_total,
        "sinistros_total_rs": sinistros_total,
        "loss_ratio_medio_pct": round(loss_ratio_medio, 1),
        "despesa_media_pct": round(despesa_media, 1),
        "combined_ratio_medio_pct": round(combined_ratio_medio, 1),
        "resultado_subscricao_rs": round(resultado_subscricao, 2),
        "vazamento_fraude_total_rs": float(
            df["vazamento_fraude_anual_rs"].sum()
        ),
        "custo_oficina_excedente_rs": float(
            df["custo_oficina_excedente_rs"].sum()
        ),
        "dreno_atuarial_total_rs": float(df["dreno_atuarial_total_rs"].sum()),
        "sla_medio_dias": round(
            float(df["tempo_medio_regulacao_dias"].mean()), 1
        ),
    }


def summarize_kpis(df: pd.DataFrame) -> InsurTechKpiSummary:
    """Retorna os KPIs atuariais encapsulados em dataclass tipada."""
    kpis = compute_executive_kpis(df)
    return InsurTechKpiSummary(
        total_clusters=int(kpis["total_clusters"]),
        apolices_ativas=int(kpis["apolices_ativas"]),
        premio_ganho_total_rs=kpis["premio_ganho_total_rs"],
        sinistros_total_rs=kpis["sinistros_total_rs"],
        loss_ratio_medio_pct=kpis["loss_ratio_medio_pct"],
        despesa_media_pct=kpis["despesa_media_pct"],
        combined_ratio_medio_pct=kpis["combined_ratio_medio_pct"],
        resultado_subscricao_rs=kpis["resultado_subscricao_rs"],
        vazamento_fraude_total_rs=kpis["vazamento_fraude_total_rs"],
        custo_oficina_excedente_rs=kpis["custo_oficina_excedente_rs"],
        dreno_atuarial_total_rs=kpis["dreno_atuarial_total_rs"],
        sla_medio_dias=kpis["sla_medio_dias"],
    )


def simulate_shield_plan(
    df: pd.DataFrame,
    config: Optional[InsurTechConfig] = None,
) -> Dict[str, float]:
    """Simula de forma vetorizada o Plano de Blindagem Atuarial Completa."""
    cfg = config or InsurTechConfig()
    kpis = compute_executive_kpis(df)

    siu_score = df["score_fraude_siu"].to_numpy(dtype=float)
    vazamento = df["vazamento_fraude_anual_rs"].to_numpy(dtype=float)
    sinistros = df["sinistros_ocorridos_anual_rs"].to_numpy(dtype=float)
    loss_ratio = df["loss_ratio_pct"].to_numpy(dtype=float)
    rede_ref = df["rede_referenciada_pct"].to_numpy(dtype=float)
    custo_oficina = df["custo_oficina_excedente_rs"].to_numpy(dtype=float)
    ubi_bool = df["possui_telemetria_ubi"].astype(bool).to_numpy()
    is_heavy = df["carteira"].isin(HEAVY_FLEET_PORTFOLIOS).to_numpy()

    elig_fraude = siu_score >= cfg.fraud_siu_min_score
    fraud_rate = np.where(
        siu_score > cfg.fraud_siu_high_score,
        cfg.fraud_capture_high,
        np.where(elig_fraude, cfg.fraud_capture_moderate, 0.0),
    )
    row_fraud = vazamento * fraud_rate

    elig_ubi = (~ubi_bool) & (
        (loss_ratio >= cfg.ubi_loss_ratio_trigger_pct) | is_heavy
    )
    base_claims = np.maximum(0.0, sinistros - row_fraud)
    ubi_rate = np.where(
        is_heavy, cfg.ubi_reduction_heavy, cfg.ubi_reduction_light
    )
    row_ubi = np.where(elig_ubi, base_claims * ubi_rate, 0.0)

    elig_rede = rede_ref < cfg.audited_network_min_pct
    row_rede = np.where(elig_rede, custo_oficina * cfg.audited_network_capture, 0.0)

    econ_fraude = float(row_fraud.sum())
    econ_ubi = float(row_ubi.sum())
    econ_rede = float(row_rede.sum())
    investimento_ano1 = float(
        elig_fraude.sum() * cfg.cost_antifraud_cluster_rs
        + elig_ubi.sum() * cfg.cost_ubi_telemetry_cluster_rs
        + elig_rede.sum() * cfg.cost_audited_network_cluster_rs
    )
    clusters_impactados = int((elig_fraude | elig_ubi | elig_rede).sum())

    econ_total = econ_fraude + econ_ubi + econ_rede
    premio_total = kpis["premio_ganho_total_rs"]
    sinistros_proj = max(0.0, kpis["sinistros_total_rs"] - econ_total)
    lr_proj = (
        (sinistros_proj / premio_total) * 100.0 if premio_total > 0 else 0.0
    )
    cr_proj = lr_proj + kpis["despesa_media_pct"]
    ganho_liq = econ_total - investimento_ano1
    payback = (
        (investimento_ano1 / econ_total) * 12.0 if econ_total > 0 else 0.0
    )
    roi = econ_total / investimento_ano1 if investimento_ano1 > 0 else 0.0

    return {
        "loss_ratio_projetado_pct": round(lr_proj, 1),
        "combined_ratio_projetado_pct": round(cr_proj, 1),
        "economia_fraude_rs": round(econ_fraude, 2),
        "economia_telemetria_rs": round(econ_ubi, 2),
        "economia_oficinas_rs": round(econ_rede, 2),
        "economia_total_rs": round(econ_total, 2),
        "investimento_ano1_rs": round(investimento_ano1, 2),
        "ganho_liquido_ano1_rs": round(ganho_liq, 2),
        "payback_meses": round(payback, 1),
        "roi_ano1_multiplo": round(roi, 2),
        "clusters_impactados": float(clusters_impactados),
    }


def responder_pergunta_1(df: pd.DataFrame) -> pd.DataFrame:
    """Pergunta 1: Quais carteiras/regiões têm maior Combined Ratio e dreno?"""
    work = df.copy()
    work["despesa_rs"] = work["premio_ganho_anual_rs"] * (
        work["despesa_comercial_admin_pct"] / 100.0
    )
    summary = (
        work.groupby("carteira", as_index=False)
        .agg(
            clusters=("id_cluster", "count"),
            premio_rs=("premio_ganho_anual_rs", "sum"),
            sinistros_rs=("sinistros_ocorridos_anual_rs", "sum"),
            despesa_rs=("despesa_rs", "sum"),
            dreno_atuarial_rs=("dreno_atuarial_total_rs", "sum"),
        )
    )
    summary["loss_ratio_pct"] = (
        (summary["sinistros_rs"] / summary["premio_rs"]) * 100.0
    ).round(1)
    summary["despesa_pct"] = (
        (summary["despesa_rs"] / summary["premio_rs"]) * 100.0
    ).round(1)
    summary["combined_ratio_pct"] = (
        summary["loss_ratio_pct"] + summary["despesa_pct"]
    ).round(1)
    return summary.sort_values(
        "combined_ratio_pct", ascending=False
    ).reset_index(drop=True)


def responder_pergunta_2(df: pd.DataFrame) -> pd.DataFrame:
    """Pergunta 2: Qual o impacto da Telemetria UBI na sinistralidade e SIU?"""
    work = df.copy()
    work["possui_ubi_bool"] = work["possui_telemetria_ubi"].astype(bool)
    work["despesa_rs"] = work["premio_ganho_anual_rs"] * (
        work["despesa_comercial_admin_pct"] / 100.0
    )
    summary = (
        work.groupby("possui_ubi_bool", as_index=False)
        .agg(
            clusters=("id_cluster", "count"),
            premio_rs=("premio_ganho_anual_rs", "sum"),
            sinistros_rs=("sinistros_ocorridos_anual_rs", "sum"),
            despesa_rs=("despesa_rs", "sum"),
            score_siu_medio=("score_fraude_siu", "mean"),
        )
    )
    summary["loss_ratio_pct"] = (
        (summary["sinistros_rs"] / summary["premio_rs"]) * 100.0
    ).round(1)
    summary["combined_ratio_pct"] = (
        summary["loss_ratio_pct"]
        + (summary["despesa_rs"] / summary["premio_rs"]) * 100.0
    ).round(1)
    summary["score_siu_medio"] = summary["score_siu_medio"].round(1)
    return summary.sort_values("possui_ubi_bool").reset_index(drop=True)


def responder_pergunta_3(
    df: pd.DataFrame,
    config: Optional[InsurTechConfig] = None,
) -> Dict[str, float]:
    """Pergunta 3: Qual o ROI, payback e novo Combined Ratio do Plano Shield?"""
    return simulate_shield_plan(df, config=config)


def answer_business_questions(
    df: pd.DataFrame,
    config: Optional[InsurTechConfig] = None,
) -> Dict[str, Any]:
    """Consolida as respostas analíticas para as 3 perguntas de negócio."""
    return {
        "pergunta_1_carteiras": responder_pergunta_1(df),
        "pergunta_2_telemetria_ubi": responder_pergunta_2(df),
        "pergunta_3_plano_blindagem": responder_pergunta_3(df, config=config),
    }


def export_static_charts(df: pd.DataFrame, output_dir: Path) -> Tuple[Path, Path]:
    """Gera gráficos executivos estáticos em alta resolução (300 DPI)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    summary = responder_pergunta_1(df)
    severity_palette = {
        "Motocicletas & Delivery Urbano": "#dc2626",
        "Frota Comercial & Utilitários": "#ea580c",
        "Auto Passeio Popular & Hatch": "#0284c7",
        "SUV & Premium": "#059669",
    }

    fig1, ax1 = plt.subplots(figsize=(10.5, 5.5))
    sns.barplot(
        data=summary,
        x="combined_ratio_pct",
        y="carteira",
        hue="carteira",
        palette=severity_palette,
        legend=False,
        ax=ax1,
    )
    ax1.axvline(100.0, color="#111827", linestyle="--", linewidth=1.6)
    ax1.text(
        101.0,
        len(summary) - 0.65,
        "Breakeven SUSEP (100%)",
        color="#111827",
        fontsize=9,
        fontweight="bold",
    )
    for idx, row in summary.iterrows():
        ax1.text(
            float(row["combined_ratio_pct"]) - 2.0,
            idx,
            f"{row['combined_ratio_pct']:.1f}%  |  LR {row['loss_ratio_pct']:.1f}%",
            va="center",
            ha="right",
            fontsize=9.5,
            fontweight="bold",
            color="white",
        )
    ax1.set_xlim(0, max(142.0, float(summary["combined_ratio_pct"].max()) + 22.0))
    ax1.set_title(
        "ClaimShield — Combined Ratio SUSEP Ponderado por Carteira (Linha = 100%)",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_xlabel("Combined Ratio Ponderado (%)")
    ax1.set_ylabel("")
    plt.tight_layout()
    chart_1 = output_dir / "01_combined_ratio_por_carteira.png"
    fig1.savefig(chart_1, dpi=300)
    plt.close(fig1)

    plot_df = df.copy()
    plot_df["telemetria_label"] = np.where(
        plot_df["possui_telemetria_ubi"].astype(bool),
        "Com Telemetria UBI",
        "Sem Telemetria UBI",
    )
    siu_palette = {
        "Baixo Risco (< 35)": "#059669",
        "Suspeita Moderada (35 - 65)": "#f59e0b",
        "Alerta SIU (> 65)": "#dc2626",
    }
    fig2, ax2 = plt.subplots(figsize=(10.5, 5.5))
    sns.boxplot(
        data=plot_df,
        x="telemetria_label",
        y="loss_ratio_pct",
        hue="tier_fraude_siu",
        order=["Sem Telemetria UBI", "Com Telemetria UBI"],
        hue_order=[
            "Baixo Risco (< 35)",
            "Suspeita Moderada (35 - 65)",
            "Alerta SIU (> 65)",
        ],
        palette=siu_palette,
        ax=ax2,
    )
    ax2.axhline(60.0, color="#059669", linestyle=":", linewidth=1.2)
    ax2.axhline(75.0, color="#dc2626", linestyle="--", linewidth=1.2)
    ax2.set_title(
        "Impacto da Telemetria UBI e Alerta SIU na Sinistralidade (Loss Ratio)",
        fontsize=12,
        fontweight="bold",
    )
    ax2.set_xlabel("Cobertura de Telemetria Conectada (UBI)")
    ax2.set_ylabel("Loss Ratio (%)")
    ax2.legend(title="Classificação SIU", loc="upper right")
    plt.tight_layout()
    chart_2 = output_dir / "02_telemetria_ubi_vs_loss_ratio.png"
    fig2.savefig(chart_2, dpi=300)
    plt.close(fig2)

    return chart_1, chart_2


def export_interactive_dashboard(df: pd.DataFrame, output_dir: Path) -> Path:
    """Cria matriz interativa Plotly Dark de Risco SIU vs Combined Ratio."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_df = df.copy()
    plot_df["telemetria_status"] = np.where(
        plot_df["possui_telemetria_ubi"].astype(bool),
        "Com Telemetria UBI",
        "Sem Telemetria UBI",
    )

    fig = px.scatter(
        plot_df,
        x="score_fraude_siu",
        y="combined_ratio_pct",
        size="dreno_atuarial_total_rs",
        color="carteira",
        hover_data=[
            "id_cluster",
            "regiao",
            "loss_ratio_pct",
            "rede_referenciada_pct",
            "telemetria_status",
        ],
        title=(
            "ClaimShield — Matriz de Risco SIU vs. Combined Ratio SUSEP "
            "(Tamanho = Dreno Atuarial Anual em R$)"
        ),
        labels={
            "score_fraude_siu": "Score de Propensão a Fraude SIU (0-100)",
            "combined_ratio_pct": "Combined Ratio SUSEP (%)",
            "carteira": "Carteira de Seguros",
        },
        template="plotly_dark",
    )
    fig.add_hline(y=100.0, line_dash="dash", line_color="#ef4444")
    fig.add_vline(x=65.0, line_dash="dot", line_color="#f59e0b")
    html_path = output_dir / "03_matriz_fraude_siu_interativa.html"
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    return html_path


def export_visual_reports(
    df: pd.DataFrame,
    output_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """Exporta todos os artefatos visuais estáticos e interativos."""
    target_dir = output_dir or OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    chart_1, chart_2 = export_static_charts(df, target_dir)
    html_path = export_interactive_dashboard(df, target_dir)
    return {
        "combined_ratio_chart": chart_1,
        "telemetria_ubi_chart": chart_2,
        "matriz_siu_html": html_path,
    }


def main() -> None:
    """Executa o pipeline completo ClaimShield sem sobrescrever a base."""
    df = load_or_generate_dataset()
    kpis = compute_executive_kpis(df)
    plan = simulate_shield_plan(df)
    export_visual_reports(df, OUTPUT_DIR)

    print("=== CLAIMSHIELD ANALYTICS — RESUMO EXECUTIVO ATUARIAL ===")
    print(
        f"Clusters Analisados: {int(kpis['total_clusters'])} "
        f"({int(kpis['apolices_ativas']):,} apólices ativas)"
    )
    print(f"Prêmio Ganho Anual: R$ {kpis['premio_ganho_total_rs']:,.2f}")
    print(f"Loss Ratio Médio: {kpis['loss_ratio_medio_pct']:.1f}%")
    print(f"Combined Ratio SUSEP: {kpis['combined_ratio_medio_pct']:.1f}%")
    print(f"Dreno Atuarial Total: R$ {kpis['dreno_atuarial_total_rs']:,.2f}")
    print(
        f"Plano Blindagem Completa -> Loss Ratio: "
        f"{plan['loss_ratio_projetado_pct']:.1f}% | "
        f"Combined Ratio: {plan['combined_ratio_projetado_pct']:.1f}% | "
        f"Payback: {plan['payback_meses']:.1f} meses | "
        f"ROI Ano 1: {plan['roi_ano1_multiplo']:.2f}x"
    )
    print(f"Artefatos visuais salvos em: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
