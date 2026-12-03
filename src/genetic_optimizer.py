"""Otimizador de compras de reposição usando Algoritmo Genético (NumPy / Python puro)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_CANDIDATES_PATH = Path("outputs/produtos_candidatos.csv")
DEFAULT_NLP_SCORES_PATH = Path("outputs/nlp_scores.csv")
DEFAULT_FOOTBALL_BOOST_PATH = Path("outputs/football_boost.json")
DEFAULT_CONVERGENCE_CHART = Path("outputs/charts/convergencia_ag.png")
DEFAULT_BASKET_OUTPUT = Path("outputs/cesta_otimizada.csv")


@dataclass
class GAConfig:
    """Configuração de parâmetros e restrições do Algoritmo Genético."""

    orcamento_max: float = 15000.0
    capacidade_max_unidades: int = 1500
    population_size: int = 120
    generations: int = 180
    tournament_k: int = 3
    crossover_rate: float = 0.85
    mutation_rate: float = 0.015
    elitism_count: int = 2
    penalty_weight: float = 500.0
    seed: int = 42


def _load_nlp_factors(
    candidates: pd.DataFrame,
    nlp_scores_path: str | Path | None,
) -> np.ndarray:
    """Mapeia o fator de ajuste de prioridade vindo do modelo Hugging Face."""
    factors = np.ones(len(candidates), dtype=float)
    if not nlp_scores_path or not Path(nlp_scores_path).exists():
        return factors

    scores_df = pd.read_csv(nlp_scores_path)
    prod_map = (
        scores_df[scores_df["Escopo"] == "produto"]
        .set_index("Chave")["Fator_NLP"]
        .to_dict()
    )
    cat_map = (
        scores_df[scores_df["Escopo"] == "categoria"]
        .set_index("Chave")["Fator_NLP"]
        .to_dict()
    )

    for idx, row in candidates.iterrows():
        prod_name = str(row["Product_Name"])
        cat_name = str(row["Category"])
        if prod_name in prod_map:
            factors[idx] = float(prod_map[prod_name])
        elif cat_name in cat_map:
            factors[idx] = float(cat_map[cat_name])
    return factors


def _load_football_factors(
    candidates: pd.DataFrame,
    football_boost_path: str | Path | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Mapeia o fator de priorização da API-Futebol para cerveja ou Beverages."""
    factors = np.ones(len(candidates), dtype=float)
    metadata: dict[str, Any] = {
        "ha_jogo_proximo": False,
        "fator_boost": 1.0,
        "target_scope": "Beverages",
        "status_api": "not_loaded",
    }
    if not football_boost_path or not Path(football_boost_path).exists():
        return factors, metadata

    metadata = json.loads(Path(football_boost_path).read_text(encoding="utf-8"))
    boost = float(metadata.get("fator_boost", 1.0))
    if boost == 1.0:
        return factors, metadata

    scope = metadata.get("target_scope", "Beverages")
    if scope == "beer_products":
        mask = candidates["Product_Name"].astype(str).str.contains(
            r"beer|cerveja", case=False, regex=True, na=False
        )
    else:
        mask = candidates["Category"].astype(str) == "Beverages"

    factors[mask.to_numpy()] = boost
    return factors, metadata


def compute_item_priorities(
    candidates: pd.DataFrame,
    nlp_scores_path: str | Path | None = DEFAULT_NLP_SCORES_PATH,
    football_boost_path: str | Path | None = DEFAULT_FOOTBALL_BOOST_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Calcula a prioridade composta de cada produto candidato."""
    df = candidates.copy().reset_index(drop=True)

    # 1. Criticidade de estoque: déficit relativo + giro normalizado + bônus Backordered
    reorder_level = np.maximum(df["Reorder_Level"].to_numpy(dtype=float), 1.0)
    stock_qty = df["Stock_Quantity"].to_numpy(dtype=float)
    deficit_ratio = np.clip((reorder_level - stock_qty) / reorder_level, 0.0, 1.0)

    turnover = df["Inventory_Turnover_Rate"].to_numpy(dtype=float)
    turnover_norm = turnover / max(float(turnover.max()), 1.0)

    backorder_bonus = np.where(df["Status"].astype(str) == "Backordered", 0.15, 0.0)
    base_criticality = 1.0 + 1.5 * deficit_ratio + 1.2 * turnover_norm + backorder_bonus

    # 2. Fator NLP (Hugging Face)
    nlp_factors = _load_nlp_factors(df, nlp_scores_path)

    # 3. Fator Esportivo (API-Futebol)
    football_factors, football_meta = _load_football_factors(df, football_boost_path)

    # 4. Penalidade para validade curta/vencida combinada com giro baixo
    median_turnover = float(np.median(turnover))
    days_exp = df["Days_To_Expiration"].to_numpy(dtype=float)
    low_turnover = turnover < median_turnover
    expiration_penalty = np.ones(len(df), dtype=float)
    expiration_penalty[(days_exp <= 14) & low_turnover] = 0.55
    expiration_penalty[(days_exp < 0) & low_turnover] = 0.35

    final_priority = base_criticality * nlp_factors * football_factors * expiration_penalty

    df["Criticidade_Base"] = np.round(base_criticality, 4)
    df["Fator_NLP"] = np.round(nlp_factors, 4)
    df["Fator_Futebol"] = np.round(football_factors, 4)
    df["Penalidade_Validade"] = np.round(expiration_penalty, 4)
    df["Prioridade_Composta"] = np.round(final_priority, 4)

    return df, football_meta


def _evaluate_population(
    population: np.ndarray,
    priorities: np.ndarray,
    costs: np.ndarray,
    units: np.ndarray,
    config: GAConfig,
) -> np.ndarray:
    """Calcula o fitness de todos os indivíduos com penalidade severa para violações."""
    total_priority = population @ priorities
    total_cost = population @ costs
    total_units = population @ units

    excess_budget_ratio = np.maximum(0.0, total_cost - config.orcamento_max) / max(config.orcamento_max, 1.0)
    excess_units_ratio = np.maximum(0.0, total_units - config.capacidade_max_unidades) / max(
        float(config.capacidade_max_unidades), 1.0
    )

    penalty = config.penalty_weight * (excess_budget_ratio + excess_units_ratio)
    # Penalidade extra fixa se houver qualquer violação para garantir preferência por soluções factíveis
    infeasible = (total_cost > config.orcamento_max) | (total_units > config.capacidade_max_unidades)
    penalty = penalty + np.where(infeasible, 50.0, 0.0)

    return total_priority - penalty


def _tournament_selection(
    population: np.ndarray,
    fitness: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Seleção por torneio vetorizada."""
    pop_size = len(population)
    contenders = rng.integers(0, pop_size, size=(pop_size, k))
    contender_fitness = fitness[contenders]
    winners_idx = contenders[np.arange(pop_size), np.argmax(contender_fitness, axis=1)]
    return population[winners_idx].copy()


def _one_point_crossover(
    parents: np.ndarray,
    crossover_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Cruzamento de um ponto entre pares de pais."""
    offspring = parents.copy()
    pop_size, n_genes = offspring.shape
    if n_genes < 2:
        return offspring

    for i in range(0, pop_size - 1, 2):
        if rng.random() < crossover_rate:
            point = int(rng.integers(1, n_genes))
            child1 = np.concatenate([parents[i, :point], parents[i + 1, point:]])
            child2 = np.concatenate([parents[i + 1, :point], parents[i, point:]])
            offspring[i] = child1
            offspring[i + 1] = child2
    return offspring


def _mutate(
    population: np.ndarray,
    mutation_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mutação bit-flip independente por gene."""
    mutation_mask = rng.random(population.shape) < mutation_rate
    return np.bitwise_xor(population, mutation_mask.astype(np.int8))


def _greedy_baseline(
    df: pd.DataFrame,
    orcamento_max: float,
    capacidade_max: int,
) -> dict[str, Any]:
    """Seleção ingênua/gulosa baseada apenas em menor estoque e maior preço/giro simples."""
    ordered = df.sort_values(
        by=["Stock_Quantity", "Inventory_Turnover_Rate"],
        ascending=[True, False],
    )
    selected_indices: list[int] = []
    spent = 0.0
    used_units = 0

    for idx, row in ordered.iterrows():
        cost = float(row["Reorder_Cost"])
        qty = int(row["Reorder_Quantity"])
        if spent + cost <= orcamento_max and used_units + qty <= capacidade_max:
            selected_indices.append(int(idx))
            spent += cost
            used_units += qty

    selected_df = df.loc[selected_indices]
    return {
        "metodo": "Guloso Ingênuo (Menor Estoque + Maior Giro)",
        "itens_selecionados": int(len(selected_df)),
        "custo_total": round(spent, 2),
        "unidades_totais": int(used_units),
        "prioridade_total": round(float(selected_df["Prioridade_Composta"].sum()), 4),
    }


def _save_convergence_chart(
    best_history: list[float],
    mean_history: list[float],
    chart_path: Path,
) -> None:
    """Salva gráfico de evolução do fitness por geração."""
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    gens = range(1, len(best_history) + 1)
    ax.plot(gens, best_history, label="Melhor Fitness (Elitismo)", linewidth=2.2, color="#1f77b4")
    ax.plot(gens, mean_history, label="Fitness Médio da População", linewidth=1.6, linestyle="--", color="#ff7f0e")
    ax.set_title("Evolução do Fitness no Algoritmo Genético")
    ax.set_xlabel("Geração")
    ax.set_ylabel("Fitness")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)


def run_genetic_optimization(
    candidates_path: str | Path = DEFAULT_CANDIDATES_PATH,
    nlp_scores_path: str | Path | None = DEFAULT_NLP_SCORES_PATH,
    football_boost_path: str | Path | None = DEFAULT_FOOTBALL_BOOST_PATH,
    convergence_chart_path: str | Path = DEFAULT_CONVERGENCE_CHART,
    basket_output_path: str | Path = DEFAULT_BASKET_OUTPUT,
    config: GAConfig | None = None,
) -> dict[str, Any]:
    """Executa o Algoritmo Genético e compara o resultado contra o baseline guloso."""
    cfg = config or GAConfig()
    cand_path = Path(candidates_path)
    if not cand_path.exists():
        raise FileNotFoundError(f"Arquivo de candidatos não encontrado: {cand_path.resolve()}")

    raw_candidates = pd.read_csv(cand_path)
    if raw_candidates.empty:
        raise ValueError("O arquivo de produtos candidatos está vazio.")

    df, football_meta = compute_item_priorities(
        raw_candidates,
        nlp_scores_path=nlp_scores_path,
        football_boost_path=football_boost_path,
    )

    priorities = df["Prioridade_Composta"].to_numpy(dtype=float)
    costs = df["Reorder_Cost"].to_numpy(dtype=float)
    units = df["Reorder_Quantity"].to_numpy(dtype=float)
    n_items = len(df)

    rng = np.random.default_rng(cfg.seed)
    # Inicialização com densidade realista para explorar soluções próximas ao limite do orçamento
    avg_cost = max(float(np.mean(costs)), 1.0)
    avg_units = max(float(np.mean(units)), 1.0)
    target_fraction = min(
        0.45,
        max(0.05, min(cfg.orcamento_max / (n_items * avg_cost), cfg.capacidade_max_unidades / (n_items * avg_units))),
    )
    population = (rng.random((cfg.population_size, n_items)) < target_fraction).astype(np.int8)

    best_history: list[float] = []
    mean_history: list[float] = []

    best_feasible_chromosome: np.ndarray | None = None
    best_feasible_fitness = -np.inf

    for _ in range(cfg.generations):
        fitness = _evaluate_population(population, priorities, costs, units, cfg)

        # Atualiza melhor solução factível já vista
        total_costs = population @ costs
        total_units = population @ units
        feasible_mask = (total_costs <= cfg.orcamento_max) & (total_units <= cfg.capacidade_max_unidades)
        if np.any(feasible_mask):
            feasible_indices = np.where(feasible_mask)[0]
            gen_best_feasible_idx = feasible_indices[int(np.argmax(fitness[feasible_indices]))]
            if fitness[gen_best_feasible_idx] > best_feasible_fitness:
                best_feasible_fitness = float(fitness[gen_best_feasible_idx])
                best_feasible_chromosome = population[gen_best_feasible_idx].copy()

        best_history.append(float(np.max(fitness)))
        mean_history.append(float(np.mean(fitness)))

        # Elitismo
        elite_indices = np.argsort(fitness)[-cfg.elitism_count :]
        elites = population[elite_indices].copy()

        selected = _tournament_selection(population, fitness, cfg.tournament_k, rng)
        offspring = _one_point_crossover(selected, cfg.crossover_rate, rng)
        offspring = _mutate(offspring, cfg.mutation_rate, rng)

        offspring[: cfg.elitism_count] = elites
        population = offspring

    # Fallback caso nenhuma solução estritamente factível tenha aparecido (improvável)
    if best_feasible_chromosome is None:
        final_fitness = _evaluate_population(population, priorities, costs, units, cfg)
        best_feasible_chromosome = population[int(np.argmax(final_fitness))].copy()
        best_feasible_fitness = float(np.max(final_fitness))

    _save_convergence_chart(best_history, mean_history, Path(convergence_chart_path))

    selected_mask = best_feasible_chromosome.astype(bool)
    selected_df = df[selected_mask].sort_values(by="Prioridade_Composta", ascending=False).copy()

    basket_path = Path(basket_output_path)
    basket_path.parent.mkdir(parents=True, exist_ok=True)
    selected_df.to_csv(basket_path, index=False)

    baseline = _greedy_baseline(df, cfg.orcamento_max, cfg.capacidade_max_unidades)
    ga_priority = float(selected_df["Prioridade_Composta"].sum())
    ga_cost = float(selected_df["Reorder_Cost"].sum())
    ga_units = int(selected_df["Reorder_Quantity"].sum())

    ganho_pct = (
        round(((ga_priority - baseline["prioridade_total"]) / baseline["prioridade_total"]) * 100.0, 2)
        if baseline["prioridade_total"] > 0
        else 0.0
    )

    top_items = selected_df[
        [
            "Product_ID",
            "Product_Name",
            "Category",
            "Stock_Quantity",
            "Reorder_Level",
            "Reorder_Quantity",
            "Reorder_Cost",
            "Prioridade_Composta",
            "Status",
        ]
    ].head(15).to_dict(orient="records")

    return {
        "orcamento_max": cfg.orcamento_max,
        "capacidade_max_unidades": cfg.capacidade_max_unidades,
        "total_candidatos_avaliados": int(n_items),
        "ag_resultado": {
            "itens_selecionados": int(len(selected_df)),
            "custo_total": round(ga_cost, 2),
            "unidades_totais": ga_units,
            "prioridade_total": round(ga_priority, 4),
            "fitness_final": round(best_feasible_fitness, 4),
            "dentro_restricoes": bool(
                ga_cost <= cfg.orcamento_max and ga_units <= cfg.capacidade_max_unidades
            ),
        },
        "baseline_guloso": baseline,
        "ganho_prioridade_sobre_guloso_pct": ganho_pct,
        "impacto_futebol": {
            "ha_jogo_proximo": football_meta.get("ha_jogo_proximo", False),
            "fator_boost": football_meta.get("fator_boost", 1.0),
            "itens_com_boost_selecionados": int((selected_df["Fator_Futebol"] > 1.0).sum()),
        },
        "arquivo_cesta_otimizada": str(basket_path),
        "grafico_convergencia": str(convergence_chart_path),
        "top_15_itens": top_items,
    }


if __name__ == "__main__":
    print(json.dumps(run_genetic_optimization(), ensure_ascii=False, indent=2))
