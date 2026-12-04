"""Pipeline multiagente com CrewAI integrando EDA, API-Futebol, NLP e Algoritmo Genético."""

from __future__ import annotations

import json
import csv
import shutil
from pathlib import Path
from typing import Any

from src.eda import run_eda
from src.football_api import fetch_football_priority_boost
from src.genetic_optimizer import GAConfig, run_genetic_optimization
from src.nlp_classifier import classify_operational_reports

LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REPORT_PATH = "outputs/plano_reposicao_final.md"
CESTA_PATH = "outputs/cesta_otimizada.csv"

_LOCAL_LLM_CACHE: dict[str, tuple[Any, Any, str]] = {}

def _load_local_causal_lm(model_id: str) -> tuple[Any, Any, str]:
    """carrega modelo do hugging face"""
    if model_id in _LOCAL_LLM_CACHE:
        return _LOCAL_LLM_CACHE[model_id]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            local_files_only=True,
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
        )

    model.to(device)
    model.eval()
    _LOCAL_LLM_CACHE[model_id] = (tokenizer, model, device)
    return tokenizer, model, device


def _build_huggingface_llm():
    """Instancia via Transformers o modelo local configurado para o CrewAI."""
    from pydantic import Field
    from crewai.llms.base_llm import BaseLLM

    class LocalHuggingFaceLLM(BaseLLM):
        """Adaptador BaseLLM para execução 100% local de modelos Hugging Face."""

        llm_type: str = "huggingface_local"
        provider: str = Field(default="huggingface_local")
        max_new_tokens: int = 768

        def supports_function_calling(self) -> bool:
            return False

        def supports_stop_words(self) -> bool:
            return True

        def call(
            self,
            messages: str | list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            callbacks: list[Any] | None = None,
            available_functions: dict[str, Any] | None = None,
            from_task: Any | None = None,
            from_agent: Any | None = None,
            response_model: Any | None = None,
        ) -> str:
            import torch

            tokenizer, model, device = _load_local_causal_lm(self.model)

            if isinstance(messages, str):
                chat_messages = [{"role": "user", "content": messages}]
            else:
                chat_messages = [
                    {
                        "role": str(m.get("role", "user")),
                        "content": str(m.get("content", "")),
                    }
                    for m in messages
                ]

            if hasattr(tokenizer, "apply_chat_template"):
                prompt = tokenizer.apply_chat_template(
                    chat_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                prompt = "\n".join(f"{m['role']}: {m['content']}" for m in chat_messages) + "\nassistant:"

            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            input_len = inputs["input_ids"].shape[1]

            do_sample = self.temperature is not None and self.temperature > 0
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": tokenizer.eos_token_id,
            }
            if do_sample and self.temperature is not None:
                gen_kwargs["temperature"] = self.temperature

            with torch.no_grad():
                outputs = model.generate(**inputs, **gen_kwargs)

            generated_ids = outputs[0][input_len:]
            text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            return self._apply_stop_words(text)

    return LocalHuggingFaceLLM(
        model=LLM_MODEL,
        temperature=0.2,
        context_window_size=32768,
    )


def build_crew(
    orcamento_max: float = 15000.0,
    capacidade_max_unidades: int = 1500,
    window_days: int = 5,
    reference_date: str | None = None
):
    """construir a crew de agentes"""
    
    from crewai import Agent, Crew, Process, Task
    from crewai.tools import tool

    @tool("Executar Análise Exploratória (EDA)")
    def eda_tool(ref_date: str = "") -> str:
        """executar a analise exploratória"""
        ref = ref_date.strip() or None
        summary = run_eda(reference_date=ref)
        return json.dumps(summary, ensure_ascii=False, indent=2)

    @tool("Consultar API-Futebol (Grêmio e Internacional)")
    def football_api_tool(janela_dias: int = 5) -> str:
        """consulta api externa para definir impacto nas vendas"""
        result = fetch_football_priority_boost(window_days=janela_dias)
        return json.dumps(result, ensure_ascii=False, indent=2)

    @tool("Classificar Relatos Operacionais com Hugging Face")
    def nlp_classifier_tool(device: str = "") -> str:
        """Classifica os relatos de data/ocorrencias_loja.csv em português e gera fatores NLP."""
        summary = classify_operational_reports(device=device or None)
        return json.dumps(summary, ensure_ascii=False, indent=2)

    @tool("Otimizar Cesta de Compras com Algoritmo Genético")
    def genetic_optimizer_tool(
        orcamento: float = 15000.0,
        capacidade: int = 1500,
    ) -> str:
        """Executa o Algoritmo Genético respeitando orçamento máximo e capacidade do depósito."""
        cfg = GAConfig(
            orcamento_max=float(orcamento),
            capacidade_max_unidades=int(capacidade),
        )
        summary = run_genetic_optimization(config=cfg)
        return json.dumps(summary, ensure_ascii=False, indent=2)

    @tool("Gerar CSV da Cesta Ótima")
    def final_basket_csv_tool(caminho_saida: str = CESTA_PATH) -> str:
        """Gera o CSV final da cesta ótima a partir da cesta já calculada pelo Algoritmo Genético."""
        destination = Path(caminho_saida.strip() or CESTA_PATH)
        source = Path(CESTA_PATH)

        if not source.exists():
            summary = run_genetic_optimization(
                config=GAConfig(
                    orcamento_max=float(orcamento_max),
                    capacidade_max_unidades=int(capacidade_max_unidades),
                )
            )
            source = Path(str(summary["arquivo_cesta_otimizada"]))

        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != destination.resolve():
            shutil.copyfile(source, destination)

        with destination.open("r", encoding="utf-8", newline="") as csv_file:
            row_count = sum(1 for _ in csv.DictReader(csv_file))

        result = {
            "arquivo_cesta_otimizada": str(destination),
            "linhas_produtos": row_count,
        }
        return json.dumps(result, ensure_ascii=False, indent=2)

    llm = _build_huggingface_llm()
    report_path = Path(REPORT_PATH)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    analista_estoque_futebol = Agent(
        role="Analista de Estoque e Calendário Esportivo",
        goal=(
            "Executar a EDA do estoque do supermercado e consultar a API-Futebol "
            "para verificar jogos próximos de Grêmio e Internacional."
        ),
        backstory=(
            "Especialista em dados de varejo supermercadista e eventos esportivos regionais "
            "que afetam a demanda de bebidas."
        ),
        tools=[eda_tool, football_api_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    especialista_nlp = Agent(
        role="Especialista em Relatos Operacionais (IA)",
        goal=(
            "Classificar os relatos operacionais de data/ocorrencias_loja.csv usando "
            "Hugging Face e gerar fatores de prioridade por produto e categoria."
        ),
        backstory=(
            "Cientista de dados focado em PLN em português para transformar feedbacks de gôndola "
            "e fornecedores em sinais quantitativos de reposição."
        ),
        tools=[nlp_classifier_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    otimizador_ag = Agent(
        role="Otimizador de Compras (AG)",
        goal=(
            "Executar o Algoritmo Genético para selecionar a cesta ótima de reposição "
            f"dentro do orçamento máximo de {orcamento_max:.2f} e limite de {capacidade_max_unidades} unidades."
        ),
        backstory=(
            "Engenheiro de pesquisa operacional especialista em algoritmos evolutivos e "
            "alocação ótima de orçamento sob restrições de capacidade."
        ),
        tools=[genetic_optimizer_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    gerente_suprimentos = Agent(
        role="Gerente de Suprimentos",
        goal=(
            "Consolidar os resultados de EDA, relatos operacionais (IA), impacto dos jogos "
            "e cesta ótima do Algoritmo Genético em um plano executivo claro e acionável, "
            "gerando também o CSV final da cesta ótima."
        ),
        backstory=(
            "Gestor sênior de supply chain responsável pela decisão final de compras, "
            "controle orçamentário e prevenção de rupturas."
        ),
        tools=[final_basket_csv_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    ref_arg = reference_date or ""
    task_eda_futebol = Task(
        description=(
            f"1) Execute a ferramenta 'Executar Análise Exploratória (EDA)' passando reference_date='{ref_arg}'.\n"
            f"2) Em seguida, execute 'Consultar API-Futebol (Grêmio e Internacional)' com window_days={window_days}.\n"
            "Resuma os principais indicadores da EDA (total de registros, candidatos ativos, custo total e gráficos) "
            "e o resultado exato retornado pela API-Futebol (status_api, jogos próximos e regra aplicada)."
        ),
        expected_output=(
            "Resumo estruturado com os números exatos da EDA e o status/resultado da consulta à API-Futebol."
        ),
        agent=analista_estoque_futebol,
    )

    task_nlp = Task(
        description=(
            "Execute a ferramenta 'Classificar Relatos Operacionais com Hugging Face' sobre "
            "data/ocorrencias_loja.csv e reporte a distribuição das 3 categorias, o dispositivo usado "
            "e os produtos com maior ajuste positivo e negativo."
        ),
        expected_output=(
            "Resumo quantitativo da classificação zero-shot e dos principais fatores de ajuste por produto."
        ),
        agent=especialista_nlp,
    )

    task_ag = Task(
        description=(
            "Execute a ferramenta 'Otimizar Cesta de Compras com Algoritmo Genético' com "
            f"orcamento_max={orcamento_max} e capacidade_max_unidades={capacidade_max_unidades}.\n"
            "Apresente os resultados exatos do AG (itens, custo total, unidades totais, prioridade total), "
            "a comparação com o baseline guloso e os top 15 itens selecionados."
        ),
        expected_output=(
            "Resumo completo da otimização por Algoritmo Genético, comparativo com o método guloso e tabela dos itens."
        ),
        agent=otimizador_ag,
        context=[task_eda_futebol, task_nlp],
    )

    task_relatorio = Task(
        description=(
            "Consolide exclusivamente os dados reais retornados pelas tarefas anteriores em um relatório "
            "executivo com texto pouco técnico em português contendo:\n"
            "1. Resumo das atividades\n"
            "2. Diagnóstico de Estoque (EDA e gráficos gerados)\n"
            "3. Análise de Relatos Operacionais (Hugging Face)\n"
            "4. Impacto do Calendário Esportivo (API-Futebol: Grêmio e Internacional)\n"
            "5. Descreva o que foi priorizado na cesta ótima de compras em relação ao método guloso (AG vs. Baseline Guloso)\n"
            f"6. Execute a ferramenta 'Gerar CSV da Cesta Ótima' com caminho_saida='{CESTA_PATH}'.\n"
            "Informe no relatório o caminho do CSV e o número de produtos da cesta.\n"
            "Não invente números ou fatos que não tenham aparecido nas ferramentas.\n"
        ),
        expected_output=(
            "Relatório executivo completo em Markdown pronto para decisão de compras, "
            f"com referência ao CSV final da cesta ótima em '{CESTA_PATH}'."
        ),
        agent=gerente_suprimentos,
        context=[task_eda_futebol, task_nlp, task_ag],
        output_file=str(report_path),
    )

    crew = Crew(
        agents=[analista_estoque_futebol, especialista_nlp, otimizador_ag, gerente_suprimentos],
        tasks=[task_eda_futebol, task_nlp, task_ag, task_relatorio],
        process=Process.sequential,
        verbose=True,
    )
    return crew, report_path


def run_crew_pipeline(
    orcamento_max: float = 15000.0,
    capacidade_max_unidades: int = 1500,
    window_days: int = 5,
    reference_date: str | None = None
) -> dict[str, Any]:
    """Executa a crew e gera relatório em Markdown e cesta ótima em CSV."""
    crew, report_path = build_crew(
        orcamento_max=orcamento_max,
        capacidade_max_unidades=capacidade_max_unidades,
        window_days=window_days,
        reference_date=reference_date
    )
    crew_result = crew.kickoff()
    return {
        "modo": "crewai",
        "arquivo_relatorio": str(report_path),
        "arquivo_cesta_otimizada": str(Path(CESTA_PATH)),
        "resultado_final": str(crew_result),
    }


