# Análise de dados

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


DEFAULT_DATASET_PATH = Path("data/Grocery_Inventory_and_Sales_Dataset.csv")
DEFAULT_CHARTS_DIR = Path("outputs/charts")
DEFAULT_CANDIDATES_PATH = Path("outputs/produtos_candidatos.csv")
DEFAULT_REFERENCE_DATE = "2025-02-24"

# converte string ($4.50) em float
def _parse_currency(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")

# limpa o dataset
def load_and_clean_dataset(dataset_path: str | Path = DEFAULT_DATASET_PATH, reference_date: str | None = None) -> pd.DataFrame:
    
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset não encontrado em: {path.resolve()}")

    df = pd.read_csv(path)

    # 'Catagory' -> 'Category'
    if "Catagory" in df.columns and "Category" not in df.columns:
        df = df.rename(columns={"Catagory": "Category"})

    for col in ["Product_ID", "Product_Name", "Category", "Supplier_ID", "Supplier_Name", "Status"]:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    # remove registros sem categoria
    if "Category" in df.columns:
        df["Category"] = df["Category"].replace("", pd.NA)
        df = df.dropna(subset=["Category"]).copy()

    # Conversão de Unit_Price e colunas numéricas
    df["Unit_Price"] = _parse_currency(df["Unit_Price"])
    numeric_cols = [
        "Stock_Quantity",
        "Reorder_Level",
        "Reorder_Quantity",
        "Unit_Price",
        "Sales_Volume",
        "Inventory_Turnover_Rate",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # trata datas
    for date_col in ["Date_Received", "Last_Order_Date", "Expiration_Date"]:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    ref_str = reference_date or os.getenv("REFERENCE_DATE", DEFAULT_REFERENCE_DATE)
    ref_ts = pd.Timestamp(ref_str)

    df["Days_To_Expiration"] = (df["Expiration_Date"] - ref_ts).dt.days
    df["Days_To_Expiration"] = df["Days_To_Expiration"].fillna(0).astype(int)
    df["Reorder_Cost"] = (df["Reorder_Quantity"] * df["Unit_Price"]).round(2)
    df["Stock_Deficit"] = df["Reorder_Level"] - df["Stock_Quantity"]
    df["Below_Reorder"] = df["Stock_Quantity"] <= df["Reorder_Level"]

    return df

def generate_charts(df: pd.DataFrame, charts_dir: str | Path = DEFAULT_CHARTS_DIR) -> list[str]:
    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    saved_paths: list[str] = []

    # 1: Giro médio e volume de vendas por categoria
    cat_summary = (
        df.groupby("Category", as_index=False)
        .agg(
            Giro_Medio=("Inventory_Turnover_Rate", "mean"),
            Volume_Vendas=("Sales_Volume", "sum"),
        )
        .sort_values("Volume_Vendas", ascending=False)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.barplot(
        data=cat_summary,
        x="Giro_Medio",
        y="Category",
        hue="Category",
        legend=False,
        ax=axes[0],
        palette="viridis",
    )
    axes[0].set_title("Giro Médio de Estoque por Categoria")
    axes[0].set_xlabel("Inventory Turnover Rate (Médio)")
    axes[0].set_ylabel("Categoria")

    sns.barplot(
        data=cat_summary,
        x="Volume_Vendas",
        y="Category",
        hue="Category",
        legend=False,
        ax=axes[1],
        palette="magma",
    )
    axes[1].set_title("Volume Total de Vendas por Categoria")
    axes[1].set_xlabel("Sales Volume (Total)")
    axes[1].set_ylabel("")

    plt.tight_layout()
    chart1_path = out_dir / "giro_e_vendas_por_categoria.png"
    fig.savefig(chart1_path, dpi=150)
    plt.close(fig)
    saved_paths.append(str(chart1_path))

    # 2: Produtos abaixo do Reorder_Level por categoria e status
    below_df = df[df["Below_Reorder"]].copy()
    below_counts = (
        below_df.groupby(["Category", "Status"], as_index=False)
        .size()
        .rename(columns={"size": "Quantidade"})
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(
        data=below_counts,
        x="Category",
        y="Quantidade",
        hue="Status",
        ax=ax,
        palette="Set2",
    )
    ax.set_title("Produtos Abaixo ou no Limite de Reposição por Categoria e Status")
    ax.set_xlabel("Categoria")
    ax.set_ylabel("Quantidade de Produtos")
    ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    chart2_path = out_dir / "produtos_abaixo_reorder_por_categoria.png"
    fig.savefig(chart2_path, dpi=150)
    plt.close(fig)
    saved_paths.append(str(chart2_path))

    # 3: Dispersão entre estoque atual e giro
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_df = df.copy()
    plot_df["Perfil_Estoque"] = "Normal"
    plot_df.loc[
        (plot_df["Below_Reorder"]) & (plot_df["Inventory_Turnover_Rate"] >= plot_df["Inventory_Turnover_Rate"].median()),
        "Perfil_Estoque",
    ] = "Risco de Ruptura (Baixo Estoque + Alto Giro)"
    plot_df.loc[
        (~plot_df["Below_Reorder"]) & (plot_df["Inventory_Turnover_Rate"] < plot_df["Inventory_Turnover_Rate"].median()),
        "Perfil_Estoque",
    ] = "Excesso / Baixo Giro"

    sns.scatterplot(
        data=plot_df,
        x="Stock_Quantity",
        y="Inventory_Turnover_Rate",
        hue="Perfil_Estoque",
        alpha=0.75,
        ax=ax,
    )
    ax.set_title("Dispersão: Estoque Atual vs. Taxa de Giro (Ruptura vs. Excesso)")
    ax.set_xlabel("Stock Quantity")
    ax.set_ylabel("Inventory Turnover Rate")
    plt.tight_layout()
    chart3_path = out_dir / "dispersao_estoque_vs_giro.png"
    fig.savefig(chart3_path, dpi=150)
    plt.close(fig)
    saved_paths.append(str(chart3_path))

    return saved_paths


def extract_candidate_products(df: pd.DataFrame) -> pd.DataFrame:
    """Filtra os itens ativos/em espera que necessitam de reposição."""
    candidates = df[(df["Status"] != "Discontinued") & (df["Below_Reorder"])].copy()
    candidates = candidates.sort_values(
        by=["Stock_Deficit", "Inventory_Turnover_Rate"],
        ascending=[False, False],
    ).reset_index(drop=True)
    return candidates


def run_eda(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    charts_dir: str | Path = DEFAULT_CHARTS_DIR,
    candidates_output_path: str | Path = DEFAULT_CANDIDATES_PATH,

    reference_date: str | None = None) -> dict[str, Any]:

    df = load_and_clean_dataset(dataset_path=dataset_path, reference_date=reference_date)
    charts = generate_charts(df, charts_dir=charts_dir)
    candidates = extract_candidate_products(df)

    out_path = Path(candidates_output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(out_path, index=False)

    by_category = (
        candidates.groupby("Category")
        .agg(
            itens=("Product_ID", "count"),
            custo_total_reposicao=("Reorder_Cost", "sum"),
            unidades_reposicao=("Reorder_Quantity", "sum"),
        )
        .round(2)
        .to_dict(orient="index")
    )

    return {
        "total_registros": int(len(df)),
        "total_abaixo_reorder": int(df["Below_Reorder"].sum()),
        "total_candidatos_ativos": int(len(candidates)),
        "custo_total_candidatos": round(float(candidates["Reorder_Cost"].sum()), 2),
        "unidades_totais_candidatos": int(candidates["Reorder_Quantity"].sum()),
        "candidatos_por_categoria": by_category,
        "arquivo_candidatos": str(out_path),
        "graficos_gerados": charts,
    }


if __name__ == "__main__":
    summary = run_eda()
    print(summary)
