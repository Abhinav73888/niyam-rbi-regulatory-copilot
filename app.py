"""Local Gradio app: ask Niyam (fine-tuned model + agentic pipeline) and see the answer, its sources and the trace.

    python app.py [--model ft|ft-4bit|base]
"""
from __future__ import annotations

import argparse

import gradio as gr

from niyam.agent import ask, build_graph
from niyam.llm import Student

EXAMPLES = [
    "Within how many days must a bank reverse an unauthorised electronic debit reported by the customer?",
    "Can a bank issue a credit card without the customer's explicit consent?",
    "How often must banks carry out periodic updation of KYC for high-risk customers?",
    "What minimum CRR must a scheduled bank maintain on each day of the fortnight?",
    "What is the lock-in period for an ELSS mutual fund?",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="ft", choices=["ft", "ft-4bit", "base"])
    p.add_argument("--port", type=int, default=7870)
    a = p.parse_args()
    student = Student(a.model)
    graph = build_graph(student)

    def respond(question):
        r = ask(question, student, graph)
        src = "\n".join(f"- **[{s['n']}]** [{s['cite']}]({s['url']})" for s in r["sources"]) or "- none"
        trace = "\n".join(f"{i}. {t}" for i, t in enumerate(r["trace"], 1))
        return r["answer"], f"**Sources**\n{src}", f"**Pipeline** ({r['seconds']:.1f} s)\n{trace}"

    with gr.Blocks(title="Niyam") as demo:
        gr.Markdown("# Niyam\nCited answers on RBI Master Directions from a LoRA-fine-tuned Qwen3-1.7B with an agentic "
                    "RAG pipeline (corrective retrieval + self-check). Not legal advice.")
        q = gr.Textbox(label="Question", lines=2)
        go = gr.Button("Ask", variant="primary")
        ans = gr.Markdown()
        src = gr.Markdown()
        tr = gr.Markdown()
        gr.Examples(EXAMPLES, q)
        go.click(respond, q, [ans, src, tr])
        q.submit(respond, q, [ans, src, tr])
    demo.launch(server_port=a.port)


if __name__ == "__main__":
    main()
