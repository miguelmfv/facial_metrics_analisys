from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import quote

import pandas as pd

CLASSES = ["oval", "redondo", "quadrado", "coracao", "losango", "triangular", "alongado"]

CAMPOS_DATA = [
    "relative_path",
    "file_name",
    "source_type",
    "grupo_fi",
    "fi",
    "rotulo_primario",
    "rotulo_secundario",
    "confianca",
    "margem",
    "empate_no_topo",
]


def resumo(r):
    partes = [
        f"FI {r['fi']:.1f}",
        f"grupo {r['grupo_fi']}",
        f"preliminar: {r['rotulo_primario']}",
        f"2o: {r['rotulo_secundario']}",
        f"margem {r['margem']:.2f}",
        f"pasta: {r['source_type']}",
    ]
    if r.get("empate_no_topo"):
        partes.append("EMPATE")
    return " | ".join(partes)


def tarefa(r, prefixo_url, com_predicao):
    caminho = str(r["relative_path"]).replace("\\", "/")
    data = {"image": f"{prefixo_url}{quote(caminho)}", "resumo": resumo(r)}
    for c in CAMPOS_DATA:
        if c in r.index:
            v = r[c]
            data[c] = v.item() if hasattr(v, "item") else v
    t = {"data": data}
    if com_predicao:
        t["predictions"] = [
            {
                "model_version": "rotulagem-preliminar-v1",
                "score": float(r["confianca"]),
                "result": [
                    {
                        "from_name": "formato",
                        "to_name": "img",
                        "type": "choices",
                        "value": {"choices": [str(r["rotulo_primario"])]},
                    }
                ],
            }
        ]
    return t


def ordem_revisao(d):
    d = d.copy()
    diverge_antigo = d["rotulo_primario"].map(
        {"losango": "diamante", "oval": "oval", "quadrado": "quadrado", "redondo": "redondo"}
    )
    d["_prioridade"] = 3
    d.loc[d["margem"] < 0.34, "_prioridade"] = 2
    d.loc[diverge_antigo.notna() & (diverge_antigo != d["source_type"]), "_prioridade"] = 1
    if "empate_no_topo" in d.columns:
        d.loc[d["empate_no_topo"] == 1, "_prioridade"] = 0
    return d.sort_values(["_prioridade", "margem"]).drop(columns=["_prioridade"])


def executar(csv, saida, prefixo_url, sem_predicao, ordenar, limite):
    d = pd.read_csv(csv)
    if ordenar:
        d = ordem_revisao(d)
    if limite:
        d = d.head(limite)

    tarefas = [tarefa(r, prefixo_url, not sem_predicao) for _, r in d.iterrows()]

    saida = Path(saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(json.dumps(tarefas, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{len(tarefas)} tarefas -> {saida}")
    print(f"predicoes: {'nao' if sem_predicao else 'sim'} | ordenadas por prioridade: {ordenar}")
    print("\nprimeira tarefa:")
    print(json.dumps(tarefas[0], indent=2, ensure_ascii=False)[:700])
    faltando = [t for t in tarefas if "%" not in t["data"]["image"] and " " in t["data"]["image"]]
    if faltando:
        raise SystemExit(f"{len(faltando)} caminhos ficaram com espaco cru na URL")
    print(f"\ndistribuicao da pre-anotacao: "
          f"{pd.Series([t['data']['rotulo_primario'] for t in tarefas]).value_counts().to_dict()}")


def main():
    p = argparse.ArgumentParser(
        description="Gera o tasks.json do Label Studio a partir da rotulagem preliminar."
    )
    p.add_argument("--csv", default="resultados/rotulagem/faces-rotulagem-preliminar.csv")
    p.add_argument("--saida", default="resultados/label-studio/tasks.json")
    p.add_argument("--prefixo-url", default="/data/local-files/?d=")
    p.add_argument("--sem-predicao", action="store_true")
    p.add_argument("--sem-ordenar", dest="ordenar", action="store_false")
    p.add_argument("--limite", type=int)
    a = p.parse_args()
    executar(a.csv, a.saida, a.prefixo_url, a.sem_predicao, a.ordenar, a.limite)


if __name__ == "__main__":
    main()
