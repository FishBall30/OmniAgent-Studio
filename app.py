"""Local Gradio UI. Offline mode is always labeled and never impersonates a VLM."""
import argparse
import os
import uuid
from pathlib import Path

import gradio as gr

from agent.backends import OpenAIBackend, ScriptedBackend
from agent.factory import build_registry
from agent.runner import AgentRunner
from scripts.demo import demo_responses, fixture_image


def build_app(mode="offline", semantic=False, index_backend="faiss", data_root=".local"):
    live = mode == "live"
    label = "Live vLLM / OpenAI-compatible" if live else "OFFLINE SCRIPTED DEMO — no model inference"

    def respond(question, upload, state, history):
        if not question or not question.strip():
            raise gr.Error("Enter a question.")
        try:
            if state is None:
                session_root = Path(data_root) / uuid.uuid4().hex
                registry = build_registry(session_root, semantic=semantic, index_backend=index_backend)
                state = {"registry": registry, "runner": None}
            registry = state["registry"]
            if live:
                if state["runner"] is None:
                    backend = OpenAIBackend(os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
                                            os.getenv("VLLM_MODEL", "omnitune-vlm"),
                                            os.getenv("VLLM_API_KEY", "local"))
                    state["runner"] = AgentRunner(backend, registry)
                asset_ids = [registry.assets.add_file(upload)] if upload else []
            else:
                if upload:
                    raise gr.Error("Offline mode uses the generated fixture only; use live mode to inspect your file.")
                asset_id = registry.assets.add_bytes(fixture_image(), ".png", {"source": "synthetic fixture"})
                asset_ids = [asset_id]
                previous = state["runner"].working if state["runner"] else None
                state["runner"] = AgentRunner(ScriptedBackend(demo_responses(asset_id)), registry, working_memory=previous)
            result = state["runner"].run(question, asset_ids)
            answer = result["answer"] + "\n\n" + result["evidence_summary"]
            history = list(history or []) + [{"role": "user", "content": question},
                                             {"role": "assistant", "content": answer}]
            crop = None
            for item in result["trace"]:
                if item.get("name") == "crop_and_zoom":
                    crop = registry.assets.info(item["result"]["asset_ids"][0])["path"]
            return history[-20:], result, crop, state
        except gr.Error:
            raise
        except Exception as exc:
            raise gr.Error(f"Request failed ({type(exc).__name__}): {str(exc)[:240]}") from exc

    with gr.Blocks(title="OmniAgent Studio") as demo:
        gr.Markdown("# OmniAgent Studio\nVisual evidence • bounded tools • durable memory")
        gr.Markdown(f"**Mode: {label}**\nMemory: {'BGE semantic' if semantic else 'hash lexical test embedding'} / {index_backend}. Local, single-user research demo.")
        state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(label="Conversation", height=450)
                question = gr.Textbox(label="Question", value="Inspect the synthetic chart, calculate growth, and retrieve its memory.")
                upload = gr.File(label="Image or video (live mode only)", type="filepath",
                                 file_types=[".png", ".jpg", ".jpeg", ".webp", ".mp4", ".avi", ".mov", ".mkv"])
                submit = gr.Button("Run assistant", variant="primary")
            with gr.Column(scale=2):
                trace = gr.JSON(label="Actual tool results / memory retrieval")
                crop = gr.Image(label="Actual crop returned to the controller", type="filepath")
        submit.click(respond, [question, upload, state, chat], [chat, trace, crop, state], concurrency_limit=1, api_name="run")
        gr.Markdown("Offline responses are scripted fixtures. Live answers still require factual verification. Data remains in the local session directory; delete that directory to remove it.")
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--index-backend", choices=["faiss", "numpy"], default="faiss")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--data-root", default=".local")
    args = parser.parse_args()
    app = build_app(args.mode, args.semantic, args.index_backend, args.data_root)
    app.queue(max_size=8).launch(server_name=args.host, server_port=args.port, share=False,
                               max_file_size="100mb")
