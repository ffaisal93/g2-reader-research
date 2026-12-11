#!/usr/bin/env python3
"""Run the released VisDoM visual + BM25 text + fusion reader prompts."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import time
from pathlib import Path

import requests

from systems.b17_qwen3vl_quote_ablation.core import image_data_url


QA_PROMPTS = {
    "feta_tab": "You are a Wikipedia editor. Answer the question with a single, well-formed, factual sentence.",
    "paper_tab": "You are a research scientist. Answer the question with a concise technical phrase.",
    "scigraphqa": "You are a scientific researcher. Answer the question in 1-2 clear, evidence-based sentences.",
    "slidevqa": "You are a presentation expert. Provide the exact answer to the question as it would appear on a slide. Be direct and precise.",
    "spiqa": "You are a scientific paper author. Answer the question in 1-3 authoritative sentences.",
}

GENERIC_QA_PROMPT = (
    "Answer the question accurately and completely using the provided evidence. "
    "Be concise and directly provide every requested item."
)


def post(endpoint: str, payload: dict) -> tuple[str, dict]:
    last = None
    for attempt in range(5):
        try:
            started = time.perf_counter()
            response = requests.post(endpoint, json=payload, timeout=900)
            response.raise_for_status()
            value = response.json()
            choice = value["choices"][0]
            return choice["message"]["content"].strip(), {
                "latency_seconds": time.perf_counter() - started,
                "usage": value.get("usage", {}), "finish_reason": choice.get("finish_reason"),
            }
        except requests.RequestException as error:
            last = error
            time.sleep(2**attempt)
    raise RuntimeError(last)


def request(endpoint: str, model: str, content: str | list[dict], max_tokens: int) -> tuple[str, dict]:
    return post(endpoint, {
        "model": model, "messages": [{"role": "user", "content": content}],
        "temperature": 0, "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    })


def reader_prompt(question: str, qa_prompt: str, modality: str, contexts: str = "") -> str:
    source = "pages of a PDF document" if modality == "visual" else "chunks of a PDF document"
    element_source = "provided pages" if modality == "visual" else "provided chunks"
    prompt = f'''\n            You are tasked with answering a question based on the relevant {source}. Provide your response in the following format:
            ## Evidence:

            ## Chain of Thought:

            ## Answer:

            ___
            Instructions:

            1. Evidence Curation: Extract relevant elements (such as paragraphs, tables, figures, charts) from the {element_source} and populate them in the "Evidence" section. For each element, include the type, content, and a brief explanation of its relevance.

            2. Chain of Thought: In the "Chain of Thought" section, list out each logical step you take to derive the answer, referencing the evidence where applicable. You should perform computations if you need to to get to the answer. 

            3. Answer: {qa_prompt}
            ___
            Question: {question}'''
    if modality == "text":
        prompt += f"\n            ___\n            Context: {contexts}\n            "
    return prompt


def extract_sections(text: str) -> dict[str, str]:
    parsed = parse_sections(text)
    return {heading: parsed.get(heading, "") for heading in ("Evidence", "Chain of Thought", "Answer")}


def parse_sections(text: str) -> dict[str, str]:
    """Read explicit section labels regardless of Markdown decoration.

    Preserve an unfinished last section; never manufacture a missing answer from
    analysis. Labels must begin a line, avoiding incidental mentions in prose.
    """
    pattern = re.compile(
        r"^[ \t]*(?:\#{1,6}[ \t]*)?(?:\*\*|__)?[ \t]*"
        r"(?P<label>final[ \t]+answer|chain[ \t]+of[ \t]+thought|evidence|answer|analysis|conclusion)"
        r"[ \t]*(?:(?:\*\*|__)[ \t]*)?(?::[ \t]*(?:(?:\*\*|__)[ \t]*)?|(?=\r?$))",
        re.I | re.M,
    )
    canonical = {s.lower(): s for s in ("Evidence", "Chain of Thought", "Answer", "Analysis", "Conclusion", "Final Answer")}
    matches = list(pattern.finditer(text or ""))
    sections = {}
    for index, match in enumerate(matches):
        key = canonical[" ".join(match['label'].lower().split())]
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections[key] = text[match.end():end].strip()
    return sections


def combine_prompt(question: str, visual: dict, textual: dict) -> str:
    return f'''\n            Analyze the following two responses to the question: "{question}"

            Response 1:
            Evidence: {visual.get('Evidence', 'Evidence not available')}
            Chain of Thought: {visual.get('Chain of Thought', 'CoT not available')}
            Final Answer: {visual['Answer']}

            Response 2:
            Evidence: {textual.get('Evidence', 'Evidence not available')}
            Chain of Thought: {textual.get('Chain of Thought', 'CoT not available')}
            Final Answer: {textual['Answer']}

            Response 1 is based on a visual q/a pipeline, and Response 2 is based on a textual q/a pipeline. 
            - In general, given both response 1 and response 2 have logical chains of thoughts, and decision boils down to evidence, you should place higher degree of trust on evidence reported in Response 1.
            - If one of the responses has declined giving a clear answer, please weigh the other answer more unless there is reasonable thought to not answer, and both thoughts are inconsistent.
            - Language of the answer should be short and direct, usually answerable in a single sentence, or phrase. You should directly give the specific response to an answer.

            Consider both chains of thought and final answers. Provide your analysis in the following format:

            ## Analysis:
            [Your detailed analysis here, evaluating the consistency of both the chains of thoughts, with respect to each other, the question and their respective answers, as well as validity of the evidence.]

            ## Conclusion:
            [Your conclusion on which answer is more likely to be correct, or if a synthesis of both is needed]

            ## Final Answer:
            [Answer the question "{question}", based on your analysis of the two candidates so far. Please ensure that answers are short and concise, similar in language to the provided answers.]
            '''


def final_answer(text: str) -> str:
    return parse_sections(text).get("Final Answer", "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--retrieval-root", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--max-pixels", type=int, default=1_003_520)
    parser.add_argument("--generic-answer-instruction", action="store_true")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.data.open() if line.strip()]
    retrieval = {}
    for path in args.retrieval_root.glob("*/retrieval.jsonl"):
        for line in path.open():
            row = json.loads(line); retrieval[row["id"]] = row["chunks"]
    if len(retrieval) != 2271:
        raise RuntimeError(f"Expected 2,271 retrieval records, found {len(retrieval)}")
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    records = args.output / "records"
    records.mkdir(parents=True, exist_ok=True)
    for done, row in enumerate(rows, 1):
        destination = records / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
        if destination.exists():
            continue
        qa_prompt = GENERIC_QA_PROMPT if args.generic_answer_instruction else QA_PROMPTS[row["dataset"]]
        visual_prompt = reader_prompt(row["question"], qa_prompt, "visual")
        visual_content = [
            {"type": "image_url", "image_url": {"url": image_data_url(Path(page["path"]), args.max_pixels)}}
            for page in row["candidate_pages"]
        ] + [{"type": "text", "text": visual_prompt}]
        contexts = "\n- ".join(chunk["text"] for chunk in retrieval[row["id"]])
        text_prompt = reader_prompt(row["question"], qa_prompt, "text", contexts)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            visual_future = pool.submit(request, args.endpoint, args.model, visual_content, 512)
            text_future = pool.submit(request, args.endpoint, args.model, text_prompt, 512)
            visual_raw, visual_generation = visual_future.result()
            text_raw, text_generation = text_future.result()
        visual = extract_sections(visual_raw)
        textual = extract_sections(text_raw)
        combined_raw, combined_generation = request(
            args.endpoint, args.model, combine_prompt(row["question"], visual, textual), 1000)
        answer = final_answer(combined_raw)
        value = {
            "id": row["id"], "question_id": row["question_id"], "dataset": row["dataset"],
            "question": row["question"], "reference_answer": row["reference_answer"],
            "answer": answer, "visual_response": visual, "textual_response": textual,
            "visual_raw": visual_raw, "textual_raw": text_raw, "combined_raw": combined_raw,
            "retrieved_chunks": retrieval[row["id"]],
            "generation": {"visual": visual_generation, "text": text_generation, "fusion": combined_generation},
            "framework": (
                "VisDoM visual+text+fusion with one dataset-independent answer instruction; "
                "ColQwen2 top5 + BM25 top5; matched 1003520 visual pixel cap"
                if args.generic_answer_instruction else
                "released VisDoM visual+text+fusion prompts; ColQwen2 top5 + BM25 top5; matched 1003520 visual pixel cap"
            ),
            "reference_used_by_generation": False,
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        print(json.dumps({"done": done, "total": len(rows), "id": row["id"], "answer_empty": not bool(answer)}), flush=True)


if __name__ == "__main__":
    main()
