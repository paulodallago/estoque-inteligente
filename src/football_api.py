"""Integração com a API-Futebol para priorização de cerveja/Beverages em dias de jogos."""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests


API_FUTEBOL_URL = os.getenv("API_FUTEBOL_URL", "https://api.api-futebol.com.br/v1").rstrip("/")
DEFAULT_BOOST_PATH = Path("outputs/football_boost.json")
TARGET_TEAMS = ("Grêmio", "Internacional")
DEFAULT_CAMPEONATO_ID = 10  # Brasileirão Série A na API-Futebol


def _normalize_text(text: str) -> str:
    """Normaliza acentos comuns para comparação de nomes de clubes."""
    replacements = str.maketrans("áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ", "aaaaeeioooucAAAAEEIOOOUC")
    return text.translate(replacements).lower().strip()


def _discover_team_ids(headers: dict[str, str], timeout: int = 15) -> dict[str, int]:
    """Consulta a tabela do campeonato para localizar os IDs de Grêmio e Internacional."""
    team_ids: dict[str, int] = {}

    env_gremio = os.getenv("GREMIO_TIME_ID")
    env_inter = os.getenv("INTER_TIME_ID")
    if env_gremio and env_gremio.isdigit():
        team_ids["Grêmio"] = int(env_gremio)
    if env_inter and env_inter.isdigit():
        team_ids["Internacional"] = int(env_inter)
    if len(team_ids) == len(TARGET_TEAMS):
        return team_ids

    resp = requests.get(
        f"{API_FUTEBOL_URL}/campeonatos/{DEFAULT_CAMPEONATO_ID}/tabela",
        headers=headers,
        timeout=timeout,
    )
    resp.raise_for_status()
    tabela = resp.json()

    if isinstance(tabela, list):
        for entry in tabela:
            time_info = entry.get("time", {})
            nome = str(time_info.get("nome_popular", ""))
            norm = _normalize_text(nome)
            if "gremio" in norm and "Grêmio" not in team_ids:
                team_ids["Grêmio"] = int(time_info["time_id"])
            elif "internacional" in norm and "Internacional" not in team_ids:
                team_ids["Internacional"] = int(time_info["time_id"])

    return team_ids


def _parse_match_date(match: dict[str, Any]) -> date | None:
    """Extrai a data da partida a partir dos campos retornados pela API-Futebol."""
    iso_val = match.get("data_realizacao_iso")
    if iso_val:
        try:
            return datetime.fromisoformat(str(iso_val).replace("Z", "+00:00")).date()
        except ValueError:
            pass

    raw_date = match.get("data_realizacao")
    if raw_date:
        for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(str(raw_date).strip(), fmt).date()
            except ValueError:
                continue
    return None


def _extract_upcoming_matches(
    team_name: str,
    time_id: int,
    headers: dict[str, str],
    ref_date: date,
    window_days: int,
    timeout: int = 15,
) -> list[dict[str, Any]]:
    """Busca próximas partidas do time e identifica jogos dentro da janela configurada."""
    resp = requests.get(
        f"{API_FUTEBOL_URL}/times/{time_id}/partidas/proximas",
        headers=headers,
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()

    matches_found: list[dict[str, Any]] = []
    if not isinstance(payload, dict):
        return matches_found

    for campeonato_slug, partidas in payload.items():
        if not isinstance(partidas, list):
            continue
        for partida in partidas:
            match_date = _parse_match_date(partida)
            dias_ate_jogo = (match_date - ref_date).days if match_date else None
            dentro_janela = (
                dias_ate_jogo is not None and 0 <= dias_ate_jogo <= window_days
            )
            matches_found.append(
                {
                    "time_consultado": team_name,
                    "time_id": time_id,
                    "campeonato": campeonato_slug,
                    "partida_id": partida.get("partida_id"),
                    "placar": partida.get("placar"),
                    "data_realizacao": match_date.isoformat() if match_date else None,
                    "dias_ate_jogo": dias_ate_jogo,
                    "dentro_janela": dentro_janela,
                    "status": partida.get("status"),
                }
            )
    return matches_found


def resolve_beer_target_scope(candidates_df: pd.DataFrame | None) -> str:
    """Define se há itens explícitos de cerveja ou se o boost recai em Beverages."""
    if candidates_df is not None and not candidates_df.empty and "Product_Name" in candidates_df.columns:
        has_beer = candidates_df["Product_Name"].astype(str).str.contains(
            r"beer|cerveja", case=False, regex=True, na=False
        ).any()
        if has_beer:
            return "beer_products"
    return "Beverages"


def fetch_football_priority_boost(
    candidates_path: str | Path | None = Path("outputs/produtos_candidatos.csv"),
    output_path: str | Path = DEFAULT_BOOST_PATH,
    window_days: int = 5,
    reference_date: str | None = None,
    match_boost_factor: float = 1.45,
) -> dict[str, Any]:
    """Consulta a API-Futebol para Grêmio e Internacional e calcula fator de priorização.

    Se não houver produtos com 'beer'/'cerveja' no CSV de candidatos, aplica o boost
    à categoria 'Beverages'. Caso API_FUTEBOL_TOKEN não esteja configurado ou ocorra erro
    de rede, registra o motivo explicitamente e mantém fator neutro (1.0).
    """
    candidates_df = None
    if candidates_path and Path(candidates_path).exists():
        candidates_df = pd.read_csv(candidates_path)
    target_scope = resolve_beer_target_scope(candidates_df)

    ref_date = (
        datetime.strptime(reference_date, "%Y-%m-%d").date()
        if reference_date
        else datetime.now(timezone.utc).date()
    )
    token = os.getenv("API_FUTEBOL_TOKEN", "").strip()

    result: dict[str, Any] = {
        "fonte": API_FUTEBOL_URL,
        "data_consulta": ref_date.isoformat(),
        "janela_dias": window_days,
        "times_monitorados": list(TARGET_TEAMS),
        "target_scope": target_scope,
        "regra_aplicada": (
            "Produtos contendo 'beer'/'cerveja'"
            if target_scope == "beer_products"
            else "Categoria 'Beverages' (proxy: nenhum produto de cerveja no CSV)"
        ),
        "ha_jogo_proximo": False,
        "fator_boost": 1.0,
        "jogos_proximos": [],
        "todas_partidas_encontradas": [],
        "status_api": "not_configured",
        "mensagem": "",
    }

    if not token:
        result["mensagem"] = (
            "API_FUTEBOL_TOKEN não definido no ambiente/.env. "
            "Boost esportivo mantido neutro (1.0) sem simulação artificial."
        )
    else:
        headers = {"Authorization": f"Bearer {token}"}
        try:
            team_ids = _discover_team_ids(headers=headers)
            all_matches: list[dict[str, Any]] = []
            for team_name, time_id in team_ids.items():
                all_matches.extend(
                    _extract_upcoming_matches(
                        team_name=team_name,
                        time_id=time_id,
                        headers=headers,
                        ref_date=ref_date,
                        window_days=window_days,
                    )
                )

            near_matches = [m for m in all_matches if m["dentro_janela"]]
            result["todas_partidas_encontradas"] = all_matches
            result["jogos_proximos"] = near_matches
            result["ha_jogo_proximo"] = len(near_matches) > 0
            result["fator_boost"] = match_boost_factor if near_matches else 1.0
            result["status_api"] = "ok"
            result["mensagem"] = (
                f"{len(near_matches)} jogo(s) de Grêmio/Internacional nos próximos {window_days} dias."
                if near_matches
                else f"Nenhum jogo de Grêmio/Internacional agendado nos próximos {window_days} dias."
            )
        except requests.RequestException as exc:
            result["status_api"] = "api_error"
            result["mensagem"] = f"Falha ao consultar API-Futebol: {exc}"

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(fetch_football_priority_boost(), ensure_ascii=False, indent=2))
