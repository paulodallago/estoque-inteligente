"""Ponto de entrada do pipeline de reposição com CrewAI."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from src.crew_pipeline import DEFAULT_REPORT_PATH, run_crew_pipeline


def main() -> None:
    """Carrega a configuração do ambiente e executa o pipeline CrewAI."""
    load_dotenv()

    result = run_crew_pipeline(
        orcamento_max=float(os.getenv("ORCAMENTO_MAX", "15000.0")),
        capacidade_max_unidades=int(os.getenv("CAPACIDADE_MAX_UNIDADES", "1500")),
        window_days=int(os.getenv("JANELA_JOGOS", "5")),
        reference_date=os.getenv("REFERENCE_DATE") or None,
        report_output_path=Path(
            os.getenv("REPORT_OUTPUT_PATH", str(DEFAULT_REPORT_PATH))
        ),
    )

    print("\n=== Execução CrewAI concluída ===")
    print(f"Relatório final salvo em: {result['arquivo_relatorio']}")


if __name__ == "__main__":
    main()
