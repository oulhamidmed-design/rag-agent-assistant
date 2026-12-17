"""Evaluate the agent on a set of questions, and compare several models (base vs fine-tuned).

    python -m eval.run_eval --models llama3.2:3b nordline-llama

Metrics, per model:
  * retrieval_hit : the expected document is among the cited sources
  * correct       : an LLM judge says the answer contains the expected fact
  * grounded      : the agent's own verification step accepted the answer
  * refusal_ok    : for out-of-scope questions, the agent says it does not know
  * latency_s     : average time per question

With LANGSMITH_API_KEY set, every run is also traced in LangSmith and the comparison is
pushed as two experiments on the same dataset (LangSmith UI > Datasets > compare).
"""

import argparse
import json
import os
import time
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.agent import build_graph
from app.agent.graph import is_yes
from app.agent.prompts import NOT_FOUND
from app.config import get_settings
from app.llm import get_chat_model, get_embeddings
from app.vectorstore import get_vectorstore

JUDGE = ChatPromptTemplate.from_messages(
    [
        ("system", "Tu es un correcteur. Réponds uniquement « oui » ou « non »."),
        (
            "human",
            "Réponse attendue : {expected}\nRéponse donnée : {answer}\n\n"
            "La réponse donnée contient-elle l'information attendue ?",
        ),
    ]
)


def evaluate_model(model: str, questions: list[dict]) -> dict:
    settings = get_settings()
    store = get_vectorstore(settings, get_embeddings(settings))
    graph = build_graph(get_chat_model(settings, model), store.as_retriever(search_kwargs={"k": settings.top_k}))
    judge = JUDGE | get_chat_model(settings) | StrOutputParser()  # same judge for every model

    rows = []
    for item in questions:
        start = time.perf_counter()
        state = graph.invoke({"question": item["question"]}, config={"run_name": f"eval-{model}"})
        latency = time.perf_counter() - start
        sources = {d.metadata.get("source") for d in state.get("documents", [])}
        if item["expected"] == "NOT_FOUND":
            correct = state["answer"] == NOT_FOUND
            rows.append(
                {
                    **item,
                    "answer": state["answer"],
                    "correct": correct,
                    "refusal": True,
                    "retrieval_hit": None,
                    "grounded": state.get("grounded"),
                    "latency_s": latency,
                }
            )
            continue
        correct = is_yes(judge.invoke({"expected": item["expected"], "answer": state["answer"]}))
        rows.append(
            {
                **item,
                "answer": state["answer"],
                "correct": correct,
                "refusal": False,
                "retrieval_hit": item["source"] in sources,
                "grounded": state.get("grounded"),
                "latency_s": latency,
            }
        )

    answerable = [r for r in rows if not r["refusal"]]
    refusals = [r for r in rows if r["refusal"]]
    summary = {
        "model": model,
        "questions": len(rows),
        "retrieval_hit": sum(r["retrieval_hit"] for r in answerable) / max(1, len(answerable)),
        "correct": sum(r["correct"] for r in answerable) / max(1, len(answerable)),
        "grounded": sum(bool(r["grounded"]) for r in rows) / len(rows),
        "refusal_ok": sum(r["correct"] for r in refusals) / max(1, len(refusals)),
        "latency_s": sum(r["latency_s"] for r in rows) / len(rows),
    }
    return {"summary": summary, "rows": rows}


def push_to_langsmith(model: str, questions: list[dict]) -> None:
    """Same comparison as an experiment in LangSmith (needs LANGSMITH_API_KEY)."""
    from langsmith import Client, evaluate

    client = Client()
    name = "rag-agent-assistant-eval"
    if not client.has_dataset(dataset_name=name):
        dataset = client.create_dataset(name)
        client.create_examples(
            dataset_id=dataset.id,
            inputs=[{"question": q["question"]} for q in questions],
            outputs=[{"expected": q["expected"], "source": q["source"]} for q in questions],
        )
    settings = get_settings()
    store = get_vectorstore(settings, get_embeddings(settings))
    graph = build_graph(get_chat_model(settings, model), store.as_retriever(search_kwargs={"k": settings.top_k}))

    def target(inputs: dict) -> dict:
        state = graph.invoke({"question": inputs["question"]})
        return {"answer": state["answer"], "sources": [d.metadata.get("source") for d in state.get("documents", [])]}

    def retrieval_hit(outputs: dict, reference_outputs: dict) -> bool:
        return not reference_outputs["source"] or reference_outputs["source"] in outputs["sources"]

    evaluate(target, data=name, evaluators=[retrieval_hit], experiment_prefix=model)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=[get_settings().chat_model])
    p.add_argument("--questions", default="eval/questions.jsonl")
    p.add_argument("--out", default="eval/results")
    args = p.parse_args()

    questions = [json.loads(line) for line in Path(args.questions).read_text(encoding="utf-8").splitlines() if line]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    summaries = []
    for model in args.models:
        result = evaluate_model(model, questions)
        Path(args.out, f"{model.replace(':', '_')}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summaries.append(result["summary"])
        if os.getenv("LANGSMITH_API_KEY"):
            push_to_langsmith(model, questions)

    print(f"{'model':<22}{'retrieval':>10}{'correct':>9}{'grounded':>10}{'refusal':>9}{'latency':>9}")
    for s in summaries:
        print(
            f"{s['model']:<22}{s['retrieval_hit']:>10.0%}{s['correct']:>9.0%}{s['grounded']:>10.0%}"
            f"{s['refusal_ok']:>9.0%}{s['latency_s']:>8.1f}s"
        )


if __name__ == "__main__":
    main()
