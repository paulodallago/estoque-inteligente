"""Ponto de entrada do pipeline de reposição com CrewAI."""

from __future__ import annotations

import sys

from src.crew_pipeline import run_crew_pipeline

DATA_REFERENCIA = "2025-02-24"
JANELA_JOGOS = 5
ESTOQUE_MAX = 1500
ORCAMENTO_MAX = 15000.0

def main() -> None:
    """Carrega a configuração do ambiente e executa o pipeline CrewAI."""

    result = run_crew_pipeline(
        orcamento_max = ORCAMENTO_MAX,
        capacidade_max_unidades = ESTOQUE_MAX,
        window_days = JANELA_JOGOS,
        reference_date = DATA_REFERENCIA
    )

    print("\n=== Execução CrewAI concluída ===")
    print(f"Relatório final salvo em: {result['arquivo_relatorio']}")
    print(f"Cesta ótima final salva em: {result['arquivo_cesta_otimizada']}")


if __name__ == "__main__":
    main()
