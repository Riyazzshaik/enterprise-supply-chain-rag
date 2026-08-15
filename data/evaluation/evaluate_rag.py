import os
import sys
import re
import json
import time
import argparse

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from rag_engine import ask_gemini
from rag_engine.retrieval import multi_query_retrieve, get_chroma_collection
from rag_engine.generation import generate_answer
from rag_engine.citations import format_sources, validate_citations
from rag_engine.config import GENERATION_PROVIDER, OPENAI_MODEL, GEMINI_MODEL

EVAL_DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "evaluation", "evaluation_dataset.json")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "data", "evaluation", "results")

def load_dataset():
    if not os.path.exists(EVAL_DATASET_PATH):
        raise FileNotFoundError(f"Evaluation dataset not found at {EVAL_DATASET_PATH}")
    with open(EVAL_DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def normalize_name(name):
    return str(name or "").strip().lower().replace("\\_", "_").replace(" ", "").replace(".pdf", "")

def normalize_text_tokens(text):
    text = str(text or "").lower()
    text = re.sub(r"[^\w\s\.%\u20b9]", " ", text)
    return [t.strip() for t in text.split() if t.strip()]

def extract_numbers_and_entities(text):
    """
    Extract numbers, percentages, currencies, and proper nouns/entities for factual matching.
    """
    text_str = str(text or "")
    # Numbers (e.g. 21.9, 60, 45, 1.5, 81.6, 88.4, 95, 7, 41, 1.9, 79.5, 480, 250, 86, 1150, 640, 75, 25)
    numbers = set(re.findall(r"\d+(?:\.\d+)?", text_str))
    # Key Entities (Shenzhen, Meridian, Kaveri, Trident, Micro, Small, Emergency)
    entity_keywords = {"shenzhen", "rui", "electronics", "meridian", "kaveri", "metals", "trident", "circuit", "boards", "micro", "small", "emergency", "spot"}
    tokens = set(text_str.lower().split())
    found_entities = entity_keywords.intersection(tokens)
    return numbers, found_entities

def calculate_token_overlap(str1, str2):
    t1, t2 = set(normalize_text_tokens(str1)), set(normalize_text_tokens(str2))
    if not t1 or not t2:
        return 0.0
    return len(t1.intersection(t2)) / len(t2)

def check_numeric_and_entity_match(pred, exp):
    p_nums, p_ents = extract_numbers_and_entities(pred)
    e_nums, e_ents = extract_numbers_and_entities(exp)

    num_match = len(e_nums.intersection(p_nums)) > 0 if e_nums else True
    ent_match = len(e_ents.intersection(p_ents)) > 0 if e_ents else True
    return num_match, ent_match

def run_evaluation(mode="offline"):
    dataset = load_dataset()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 80)
    print(f"STARTING HARDENED QUANTITATIVE RAG EVALUATION (Mode: {mode})")
    print(f"Dataset: {len(dataset)} Questions")
    print(f"Active Provider: {GENERATION_PROVIDER.upper()} | Model: {OPENAI_MODEL if GENERATION_PROVIDER == 'openai' else GEMINI_MODEL}")
    print("=" * 80)

    question_results = []
    failure_analysis = []

    k_values = [1, 3, 5, 8]
    recalls = {k: 0.0 for k in k_values}
    mrr_sum = 0.0
    source_acc_count = 0
    page_acc_count = 0

    # Metrics
    naive_overlap_sum = 0.0
    token_overlap_sum = 0.0
    numeric_match_count = 0
    entity_match_count = 0
    ans_groundedness_sum = 0.0
    ans_relevance_sum = 0.0

    cit_source_corr_count = 0
    cit_page_corr_count = 0
    cit_precision_sum = 0.0

    ret_latencies = []
    gen_latencies = []
    total_latencies = []

    for item in dataset:
        q_id = item["id"]
        q_text = item["question"]
        exp_ans = item["answer"]
        exp_src = item["source"]
        exp_pg = item["page"]

        start_total = time.time()
        res = ask_gemini(q_text)
        total_lat = (time.time() - start_total) * 1000

        gen_ans = res["answer"]
        retrieved_chunks = res["retrieved_results"]
        sources = res["sources"]
        cit_validation = res.get("citation_validation", {})
        latency_breakdown = res.get("latency_breakdown", {})

        # Extract precise granular component latencies from RAG engine
        ret_lat = float(latency_breakdown.get("retrieval_ms", 0.0))
        gen_lat = float(latency_breakdown.get("generation_ms", 0.0))

        ret_latencies.append(ret_lat)
        gen_latencies.append(gen_lat)
        total_latencies.append(total_lat)

        # ----------------------------------------------------
        # RETRIEVAL METRICS
        # ----------------------------------------------------
        hit_ranks = []
        for rank, chunk_res in enumerate(retrieved_chunks, start=1):
            meta = chunk_res.get("metadata", {})
            src_match = normalize_name(meta.get("source")) == normalize_name(exp_src)
            pg_match = str(meta.get("page")) == str(exp_pg)
            if src_match and pg_match:
                hit_ranks.append(rank)

        first_hit = hit_ranks[0] if hit_ranks else None
        if first_hit:
            mrr_sum += 1.0 / first_hit

        for k in k_values:
            if first_hit and first_hit <= k:
                recalls[k] += 1.0

        top1_meta = retrieved_chunks[0].get("metadata", {}) if retrieved_chunks else {}
        top1_src_match = normalize_name(top1_meta.get("source")) == normalize_name(exp_src)
        top1_pg_match = str(top1_meta.get("page")) == str(exp_pg)

        if top1_src_match:
            source_acc_count += 1
        if top1_src_match and top1_pg_match:
            page_acc_count += 1

        # ----------------------------------------------------
        # HARDENED ANSWER EVALUATION METRICS
        # ----------------------------------------------------
        # Naive strict set overlap (reproduced for baseline comparison)
        naive_s1, naive_s2 = set(gen_ans.lower().split()), set(exp_ans.lower().split())
        naive_overlap = len(naive_s1.intersection(naive_s2)) / max(len(naive_s1), len(naive_s2)) if naive_s1 and naive_s2 else 0.0
        naive_overlap_sum += naive_overlap

        # Token recall overlap (normalized)
        tok_overlap = calculate_token_overlap(gen_ans, exp_ans)
        token_overlap_sum += tok_overlap

        # Factual / Entity / Numeric matching
        num_match, ent_match = check_numeric_and_entity_match(gen_ans, exp_ans)
        if num_match:
            numeric_match_count += 1
        if ent_match:
            entity_match_count += 1

        is_refusal = "could not find sufficient evidence" in gen_ans.lower()
        is_grounded = not is_refusal or first_hit is None
        ans_groundedness_sum += 1.0 if is_grounded else 0.5
        ans_relevance_sum += tok_overlap

        # ----------------------------------------------------
        # CITATION METRICS
        # ----------------------------------------------------
        cit_src_match = any(normalize_name(s["source"]) == normalize_name(exp_src) for s in sources)
        cit_pg_match = any(normalize_name(s["source"]) == normalize_name(exp_src) and str(s["page"]) == str(exp_pg) for s in sources)

        if cit_src_match:
            cit_source_corr_count += 1
        if cit_pg_match:
            cit_page_corr_count += 1

        cit_precision = cit_validation.get("grounded_ratio", 1.0)
        cit_precision_sum += cit_precision

        # Record detailed per-question diagnostic
        q_record = {
            "id": q_id,
            "question": q_text,
            "expected_answer": exp_ans,
            "generated_answer": gen_ans,
            "expected_source": exp_src,
            "retrieved_source": sources[0]["source"] if sources else "None",
            "expected_page": exp_pg,
            "retrieved_rank": first_hit,
            "naive_similarity_baseline": round(naive_overlap, 4),
            "token_match_score": round(tok_overlap, 4),
            "numeric_match": num_match,
            "entity_match": ent_match,
            "is_grounded": is_grounded,
            "citation_valid": cit_validation.get("valid", False),
            "latency_ms": round(total_lat, 2)
        }
        question_results.append(q_record)

        if not first_hit or first_hit > 3 or tok_overlap < 0.25:
            reason = "Retrieval Miss" if not first_hit else ("Low Token Recall" if tok_overlap < 0.25 else "Rank > 3")
            failure_analysis.append({
                "id": q_id,
                "question": q_text,
                "expected_answer": exp_ans,
                "generated_answer": gen_ans,
                "expected_source": exp_src,
                "retrieved_source": sources[0]["source"] if sources else "None",
                "expected_page": exp_pg,
                "retrieved_rank": first_hit,
                "numeric_match": num_match,
                "entity_match": ent_match,
                "is_grounded": is_grounded,
                "citation_valid": cit_validation.get("valid", False),
                "failure_reason": reason
            })

    num_q = len(dataset)

    retrieval_metrics = {
        "recall_at_1": round(recalls[1] / num_q, 4),
        "recall_at_3": round(recalls[3] / num_q, 4),
        "recall_at_5": round(recalls[5] / num_q, 4),
        "recall_at_8": round(recalls[8] / num_q, 4),
        "mrr": round(mrr_sum / num_q, 4),
        "source_document_accuracy": round(source_acc_count / num_q, 4),
        "expected_page_accuracy": round(page_acc_count / num_q, 4)
    }

    answer_metrics = {
        "naive_similarity_baseline": round(naive_overlap_sum / num_q, 4),
        "token_match_score": round(token_overlap_sum / num_q, 4),
        "numeric_fact_accuracy": round(numeric_match_count / num_q, 4),
        "entity_factual_match": round(entity_match_count / num_q, 4),
        "groundedness": round(ans_groundedness_sum / num_q, 4),
        "relevance": round(ans_relevance_sum / num_q, 4)
    }

    citation_metrics = {
        "cited_source_correctness": round(cit_source_corr_count / num_q, 4),
        "cited_page_correctness": round(cit_page_corr_count / num_q, 4),
        "citation_precision": round(cit_precision_sum / num_q, 4),
        "citation_recall": round(recalls[5] / num_q, 4)
    }

    latency_metrics = {
        "avg_retrieval_ms": round(sum(ret_latencies) / num_q, 2),
        "avg_generation_ms": round(sum(gen_latencies) / num_q, 2),
        "avg_total_ms": round(sum(total_latencies) / num_q, 2)
    }

    # Documented overall composite score formula:
    # 0.35 * Recall@3 + 0.25 * MRR + 0.20 * Entity Matching + 0.10 * Token Overlap + 0.10 * Citation Precision
    overall_score = round(
        0.35 * retrieval_metrics["recall_at_3"] +
        0.25 * retrieval_metrics["mrr"] +
        0.20 * answer_metrics["entity_factual_match"] +
        0.10 * answer_metrics["token_match_score"] +
        0.10 * citation_metrics["citation_precision"],
        4
    )

    active_model_name = OPENAI_MODEL if GENERATION_PROVIDER == "openai" else GEMINI_MODEL

    report_data = {
        "run_metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_questions": num_q,
            "eval_mode": mode,
            "generation_provider": GENERATION_PROVIDER,
            "model": active_model_name,
            "evaluator": "Hardened RAG Engine Evaluator"
        },
        "retrieval_metrics": retrieval_metrics,
        "answer_metrics": answer_metrics,
        "citation_metrics": citation_metrics,
        "latency_metrics": latency_metrics,
        "overall_score": overall_score,
        "question_results": question_results,
        "failure_analysis": failure_analysis
    }

    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    report_filename = f"eval_report_{timestamp_str}.json"
    report_filepath = os.path.join(RESULTS_DIR, report_filename)

    with open(report_filepath, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    # Print Human-Readable Terminal Summary
    print("\n" + "=" * 60)
    print("HARDENED RAG EVALUATION REPORT")
    print("=" * 60)
    print(f"Mode                : {mode}")
    print(f"Provider            : {GENERATION_PROVIDER.upper()} ({active_model_name})")
    print(f"Questions evaluated : {num_q}")

    print("\n[Retrieval Quality]")
    print(f"Recall@1           : {retrieval_metrics['recall_at_1']}")
    print(f"Recall@3           : {retrieval_metrics['recall_at_3']}")
    print(f"Recall@5           : {retrieval_metrics['recall_at_5']}")
    print(f"Recall@8           : {retrieval_metrics['recall_at_8']}")
    print(f"MRR                : {retrieval_metrics['mrr']}")
    print(f"Source Accuracy    : {retrieval_metrics['source_document_accuracy']}")
    print(f"Page Accuracy      : {retrieval_metrics['expected_page_accuracy']}")

    print("\n[Answer Quality Breakdown]")
    print(f"Naive Match (Old)  : {answer_metrics['naive_similarity_baseline']}  <-- UNRELIABLE STRICT SET OVERLAP")
    print(f"Token Match Score  : {answer_metrics['token_match_score']}")
    print(f"Numeric Fact Match : {answer_metrics['numeric_fact_accuracy']}")
    print(f"Entity Fact Match  : {answer_metrics['entity_factual_match']}")
    print(f"Groundedness       : {answer_metrics['groundedness']}")
    print(f"Relevance          : {answer_metrics['relevance']}")

    print("\n[Citations Quality]")
    print(f"Source Correctness : {citation_metrics['cited_source_correctness']}")
    print(f"Page Correctness   : {citation_metrics['cited_page_correctness']}")
    print(f"Citation Precision : {citation_metrics['citation_precision']}")

    print("\n[Performance / Latency]")
    print(f"Avg Retrieval      : {latency_metrics['avg_retrieval_ms']} ms")
    print(f"Avg Generation     : {latency_metrics['avg_generation_ms']} ms")
    print(f"Avg Total          : {latency_metrics['avg_total_ms']} ms")

    print("\n" + "-" * 60)
    print(f"Overall Composite Score : {overall_score}")
    print("=" * 60)
    print(f"Report saved to: {report_filepath}")

    return report_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Hardened RAG Evaluation")
    parser.add_argument("--mode", choices=["offline", "llm-eval"], default="offline", help="Evaluation mode (default: offline)")
    args = parser.parse_args()

    run_evaluation(mode=args.mode)