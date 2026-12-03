"""Módulo de classificação Zero-Shot de relatos operacionais via Hugging Face."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


DEFAULT_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
DEFAULT_OCORRENCIAS_PATH = Path("data/ocorrencias_loja.csv")
DEFAULT_CLASSIFICACOES_PATH = Path("outputs/ocorrencias_classificadas.csv")
DEFAULT_NLP_SCORES_PATH = Path("outputs/nlp_scores.csv")

CANDIDATE_LABELS = [
    "Ruptura / Alta Demanda",
    "Problema de Qualidade / Fornecedor",
    "Baixa Saída / Excesso",
]

# Pesos de ajuste aplicados sobre a confiança da classificação
LABEL_WEIGHTS = {
    "Ruptura / Alta Demanda": 0.35,
    "Problema de Qualidade / Fornecedor": -0.20,
    "Baixa Saída / Excesso": -0.40,
}


def _resolve_device(device: str | int | None = None) -> int:
    """Seleciona GPU (0) se disponível ou CPU (-1)."""
    if isinstance(device, int):
        return device
    if isinstance(device, str):
        normalized = device.strip().lower()
        if normalized == "cpu":
            return -1
        if normalized in {"gpu", "cuda"}:
            return 0 if torch.cuda.is_available() else -1
    return 0 if torch.cuda.is_available() else -1


def classify_operational_reports(
    ocorrencias_path: str | Path = DEFAULT_OCORRENCIAS_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    device: str | int | None = None,
    classified_output_path: str | Path = DEFAULT_CLASSIFICACOES_PATH,
    scores_output_path: str | Path = DEFAULT_NLP_SCORES_PATH,
) -> dict[str, Any]:
    """Classifica relatos de ocorrências da loja e gera fatores de ajuste de prioridade."""
    in_path = Path(ocorrencias_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Arquivo de ocorrências não encontrado: {in_path.resolve()}")

    df = pd.read_csv(in_path)
    if "Relato" not in df.columns:
        raise ValueError("O arquivo de ocorrências deve conter a coluna 'Relato'.")

    resolved_device = _resolve_device(device)
    try:
        # Tenta carregar primeiro do cache local para evitar requisições desnecessárias
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True)
        classifier = pipeline(
            "zero-shot-classification",
            model=model,
            tokenizer=tokenizer,
            device=resolved_device,
        )
    except OSError:
        classifier = pipeline(
            "zero-shot-classification",
            model=model_name,
            device=resolved_device,
        )

    texts = df["Relato"].astype(str).tolist()
    results = classifier(
        texts,
        candidate_labels=CANDIDATE_LABELS,
        hypothesis_template="Este relato operacional descreve {}.",
        multi_label=False,
    )
    if isinstance(results, dict):
        results = [results]

    predicted_labels: list[str] = []
    confidences: list[float] = []
    deltas: list[float] = []
    factors: list[float] = []

    for res in results:
        top_label = str(res["labels"][0])
        top_score = float(res["scores"][0])
        delta = LABEL_WEIGHTS[top_label] * top_score
        predicted_labels.append(top_label)
        confidences.append(round(top_score, 4))
        deltas.append(round(delta, 4))
        factors.append(round(max(0.2, 1.0 + delta), 4))

    df["Categoria_IA"] = predicted_labels
    df["Confianca_IA"] = confidences
    df["Delta_Prioridade_NLP"] = deltas
    df["Fator_Prioridade_NLP"] = factors

    classified_path = Path(classified_output_path)
    classified_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(classified_path, index=False)

    # Consolida por Produto e por Categoria para alimentar o Algoritmo Genético
    product_scores = (
        df.dropna(subset=["Product_Name"])
        .groupby(["Product_Name", "Category"], as_index=False)
        .agg(
            Escopo=("Product_Name", lambda _: "produto"),
            Ocorrencias=("Ocorrencia_ID", "count"),
            Delta_NLP=("Delta_Prioridade_NLP", "mean"),
            Fator_NLP=("Fator_Prioridade_NLP", "mean"),
            Categoria_Dominante=("Categoria_IA", lambda s: s.mode().iloc[0]),
        )
    )
    product_scores["Chave"] = product_scores["Product_Name"]

    category_scores = (
        df.groupby("Category", as_index=False)
        .agg(
            Escopo=("Category", lambda _: "categoria"),
            Ocorrencias=("Ocorrencia_ID", "count"),
            Delta_NLP=("Delta_Prioridade_NLP", "mean"),
            Fator_NLP=("Fator_Prioridade_NLP", "mean"),
            Categoria_Dominante=("Categoria_IA", lambda s: s.mode().iloc[0]),
        )
    )
    category_scores["Product_Name"] = ""
    category_scores["Chave"] = category_scores["Category"]

    combined_scores = pd.concat([product_scores, category_scores], ignore_index=True)
    combined_scores["Delta_NLP"] = combined_scores["Delta_NLP"].round(4)
    combined_scores["Fator_NLP"] = combined_scores["Fator_NLP"].round(4)

    scores_path = Path(scores_output_path)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    combined_scores.to_csv(scores_path, index=False)

    distribuicao = df["Categoria_IA"].value_counts().to_dict()
    return {
        "modelo_utilizado": model_name,
        "dispositivo": "cuda:0" if resolved_device == 0 else "cpu",
        "total_relatos": int(len(df)),
        "distribuicao_classes": distribuicao,
        "arquivo_classificacoes": str(classified_path),
        "arquivo_scores_nlp": str(scores_path),
        "resumo_por_produto": product_scores[
            ["Product_Name", "Category", "Categoria_Dominante", "Fator_NLP"]
        ].to_dict(orient="records"),
    }


if __name__ == "__main__":
    output = classify_operational_reports()
    print(output)
