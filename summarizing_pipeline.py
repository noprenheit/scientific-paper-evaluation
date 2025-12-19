import json
import logging
import re
import random
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
from evaluate import load as load_metric

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUTPUT_FILE = "evaluation_results_100.csv"
MAX_SAMPLES = 100

# 3 generator models
GENERATORS: List[Dict[str, Any]] = [
    {
        "label": "flan-t5-large",
        "path": "local_models/flan-t5-large",
        "kind": "seq2seq",
        "max_input": 2048,
        "generation": {"num_beams": 4, "max_new_tokens": 256, "do_sample": False},
    },
    {
        "label": "llama-3.1-8b",
        "path": "local_models/Llama-3.1-8B-Instruct",
        "kind": "causal",
        "max_input": 8192,
        "generation": {"max_new_tokens": 256, "do_sample": False},
    },
    {
        "label": "mistral-7b",
        "path": "local_models/Mistral-7B-Instruct-v0.2",
        "kind": "causal",
        "max_input": 8192,
        "generation": {"max_new_tokens": 256, "do_sample": False},
    },
]

# LLM-as-a-judge
EVALUATOR = {
    "label": "evaluator-judge",
    "path": "local_models/gemma-2-9b-it",
    "kind": "causal",
    "max_input": 8192,
    "generation": {"max_new_tokens": 128, "do_sample": False},
}

GENERATION_PROMPT = (
    "Write a faithful, ~200 word abstract that states the goal, method, findings, "
    "and significance of the paper below.\n\nPaper:\n{article}\n\nAbstract:"
)

EVAL_PROMPT = (
    "Article ID: {article_id}\n"
    "Source model: {generator_label}\n\n"
    "Reference abstract:\n{reference}\n\n"
    "Candidate abstract:\n{candidate}\n\n"
    "Score the candidate on how well it matches the reference. "
    "Use a 1-10 scale where:\n"
    "1-3: Major errors or missing key points\n"
    "4-6: Partially accurate but incomplete\n"
    "7-8: Largely accurate with minor issues\n"
    "9-10: Excellent to outstanding\n\n"
    'Reply with exactly one line of valid JSON: {{"grade": <number>, "justification": "<sentence>"}}\n'
    'Example: {{"grade": 8, "justification": "Matches key findings with minor omissions."}}'
)


def load_metrics():
    logger.info("Loading evaluation metrics (ROUGE, BERTScore)...")
    try:
        rouge = load_metric("rouge")
        bertscore = load_metric("bertscore")
        logger.info("Metrics loaded successfully")
        return rouge, bertscore
    except Exception as e:
        logger.error(f"Failed to load metrics: {e}")
        raise


def calculate_metrics(generated: str, reference: str, rouge_metric, bertscore_metric) -> Dict[str, float]:
    if not generated or not reference:
        return {
            "rouge1": None,
            "rouge2": None,
            "rougeL": None,
            "bertscore_precision": None,
            "bertscore_recall": None,
            "bertscore_f1": None,
        }
    
    try:
        # Calculate ROUGE scores
        rouge_results = rouge_metric.compute(
            predictions=[generated],
            references=[reference],
            use_stemmer=True
        )
        
        # Calculate BERTScore
        bertscore_results = bertscore_metric.compute(
            predictions=[generated],
            references=[reference],
            lang="en",
            model_type="microsoft/deberta-xlarge-mnli"  # High-quality model
        )
        
        return {
            "rouge1": round(rouge_results["rouge1"], 4),
            "rouge2": round(rouge_results["rouge2"], 4),
            "rougeL": round(rouge_results["rougeL"], 4),
            "bertscore_precision": round(bertscore_results["precision"][0], 4),
            "bertscore_recall": round(bertscore_results["recall"][0], 4),
            "bertscore_f1": round(bertscore_results["f1"][0], 4),
        }
    except Exception as e:
        logger.error(f"Metric calculation failed: {e}")
        return {
            "rouge1": None,
            "rouge2": None,
            "rougeL": None,
            "bertscore_precision": None,
            "bertscore_recall": None,
            "bertscore_f1": None,
        }


def load_model(model_cfg: Dict[str, Any]) -> Tuple[Any, Any]:
    logger.info(f"Loading {model_cfg['label']}...")
    
    model_path = str(model_cfg["path"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or '[PAD]'
    
    if model_cfg["kind"] == "causal":
        tokenizer.padding_side = "left"
    
    model_cls = AutoModelForSeq2SeqLM if model_cfg["kind"] == "seq2seq" else AutoModelForCausalLM
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    
    model = model_cls.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    
    if len(tokenizer) > model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))
    
    logger.info(f"Loaded {model_cfg['label']}")
    return model, tokenizer


def build_prompt(tokenizer: Any, model_cfg: Dict[str, Any], base_prompt: str) -> str:
    """Build prompt for generation or evaluation."""
    if model_cfg["kind"] == "causal":
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            try:
                messages = [{"role": "user", "content": base_prompt}]
                return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except:
                pass
        return f"<s>[INST] {base_prompt} [/INST]"
    return base_prompt


def run_inference(model: Any, tokenizer: Any, prompt: str, model_cfg: Dict[str, Any]) -> str:
    """Run model inference."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=model_cfg["max_input"], padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[-1]
    
    gen_kwargs = dict(model_cfg["generation"])
    gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
    gen_kwargs["eos_token_id"] = tokenizer.eos_token_id
    
    with torch.no_grad():
        output = model.generate(**inputs, **gen_kwargs)
    
    # Decode only generated tokens
    if model_cfg["kind"] == "causal":
        gen_ids = output[0, input_len:]
    else:
        gen_ids = output[0]
    
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def parse_grade(text: str) -> Optional[float]:
    try:
        # Find JSON block
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end == -1:
                return None
            json_str = text[start:end+1]
        
        data = json.loads(json_str)
        grade = float(data.get("grade", 0))
        
        # Handle 0-1 scale
        if 0 <= grade <= 1:
            grade *= 10
        
        return max(1.0, min(10.0, grade))
    except:
        return None

def main():
    torch.manual_seed(0)
    random.seed(0)
    
    # Load metrics
    rouge_metric, bertscore_metric = load_metrics()
    
    # Load dataset - create stable article_id mapping
    logger.info(f"Loading dataset ({MAX_SAMPLES} samples)...")
    ds = load_dataset("ccdv/arxiv-summarization", split=f"train[:{MAX_SAMPLES}]")
    
    # Create a stable list of articles with consistent IDs
    articles = []
    for idx, sample in enumerate(ds, start=1):
        articles.append({
            "article_id": idx,
            "article": sample["article"],
            "reference_abstract": sample["abstract"].strip()
        })
    
    logger.info(f"Loaded {len(articles)} samples with article_ids 1-{len(articles)}")
    
    results = []
    
    # Generate with each model
    for gen_cfg in GENERATORS:
        logger.info(f"=== Generating with {gen_cfg['label']} ===")
        
        gen_model, gen_tok = load_model(gen_cfg)
        gen_model.eval()
        
        # Store generations for the models
        generations = []
        
        # Process articles in order to maintain article_id consistency
        for article_data in articles:
            article_id = article_data["article_id"]
            try:
                prompt = build_prompt(
                    gen_tok, 
                    gen_cfg, 
                    GENERATION_PROMPT.format(article=article_data["article"])
                )
                generated = run_inference(gen_model, gen_tok, prompt, gen_cfg)
                generations.append({
                    "article_id": article_id,
                    "reference": article_data["reference_abstract"],
                    "generated": generated
                })
                logger.info(f"Generated for article_id={article_id} ({len(generations)}/{len(articles)})")
            except Exception as e:
                logger.error(f"Generation failed for article_id={article_id}: {e}")
                generations.append({
                    "article_id": article_id,
                    "reference": article_data["reference_abstract"],
                    "generated": ""
                })
        
        # Clean up generator
        del gen_model, gen_tok
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Calculate automatic metrics (ROUGE, BERTScore)
        logger.info(f"=== Calculating automatic metrics for {gen_cfg['label']} ===")
        for gen in generations:
            article_id = gen["article_id"]
            
            metrics = calculate_metrics(
                gen["generated"],
                gen["reference"],
                rouge_metric,
                bertscore_metric
            )
            
            # Store metrics with generation data
            gen.update(metrics)
            logger.info(
                f"Metrics for article_id={article_id}: "
                f"ROUGE-L={metrics['rougeL']}, BERTScore-F1={metrics['bertscore_f1']}"
            )
        
        # Evaluate this model's generations with grader
        logger.info(f"=== Evaluating {gen_cfg['label']} with grader model ===")
        
        eval_model, eval_tok = load_model(EVALUATOR)
        eval_model.eval()
        
        for gen in generations:
            article_id = gen["article_id"]
            
            # Skip if generation failed
            if not gen["generated"]:
                results.append({
                    "article_id": article_id,
                    "generator_model": gen_cfg["label"],
                    "grade": None,
                    "rouge1": gen["rouge1"],
                    "rouge2": gen["rouge2"],
                    "rougeL": gen["rougeL"],
                    "bertscore_precision": gen["bertscore_precision"],
                    "bertscore_recall": gen["bertscore_recall"],
                    "bertscore_f1": gen["bertscore_f1"],
                })
                logger.warning(f"Skipping evaluation for article_id={article_id} (no generation)")
                continue
            
            try:
                eval_prompt_text = EVAL_PROMPT.format(
                    article_id=article_id,
                    generator_label=gen_cfg["label"],
                    reference=gen["reference"],
                    candidate=gen["generated"]
                )
                prompt = build_prompt(eval_tok, EVALUATOR, eval_prompt_text)
                response = run_inference(eval_model, eval_tok, prompt, EVALUATOR)
                grade = parse_grade(response)
                
                results.append({
                    "article_id": article_id,
                    "generator_model": gen_cfg["label"],
                    "grade": grade if grade else None,
                    "rouge1": gen["rouge1"],
                    "rouge2": gen["rouge2"],
                    "rougeL": gen["rougeL"],
                    "bertscore_precision": gen["bertscore_precision"],
                    "bertscore_recall": gen["bertscore_recall"],
                    "bertscore_f1": gen["bertscore_f1"],
                })
                
                logger.info(f"Evaluated article_id={article_id} with {gen_cfg['label']}: grade={grade}")
            except Exception as e:
                logger.error(f"Evaluation failed for article_id={article_id} with {gen_cfg['label']}: {e}")
                results.append({
                    "article_id": article_id,
                    "generator_model": gen_cfg["label"],
                    "grade": None,
                    "rouge1": gen["rouge1"],
                    "rouge2": gen["rouge2"],
                    "rougeL": gen["rougeL"],
                    "bertscore_precision": gen["bertscore_precision"],
                    "bertscore_recall": gen["bertscore_recall"],
                    "bertscore_f1": gen["bertscore_f1"],
                })
        
        # Clean up evaluator
        del eval_model, eval_tok
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Save results
    df = pd.DataFrame(results)
    df = df.sort_values(by=["article_id", "generator_model"]).reset_index(drop=True)
    df.to_csv(OUTPUT_FILE, index=False)
    logger.info(f"\n=== Results saved to {OUTPUT_FILE} ===")
    
    # Verify consistency - each article should have exactly 3 rows (one per generator)
    article_counts = df.groupby("article_id").size()
    if not all(article_counts == len(GENERATORS)):
        logger.warning("WARNING: Not all articles have evaluations from all generators!")
        logger.warning(f"Expected {len(GENERATORS)} evaluations per article")
    else:
        logger.info(f"Verified: All {len(articles)} articles evaluated by all {len(GENERATORS)} generators")
    
    # Print summary
    valid_grades = df[df["grade"].notna()]
    if not valid_grades.empty:
        logger.info(f"\nSummary by model:")
        for model in GENERATORS:
            model_label = model["label"]
            model_data = df[df["generator_model"] == model_label]
            model_grades = model_data[model_data["grade"].notna()]["grade"]
            
            if not model_data.empty:
                logger.info(f"\n  {model_label}:")
                if not model_grades.empty:
                    logger.info(f"    Grade:          avg={model_grades.mean():.2f} (n={len(model_grades)})")
                
                # ROUGE scores
                rouge1_scores = model_data[model_data["rouge1"].notna()]["rouge1"]
                rouge2_scores = model_data[model_data["rouge2"].notna()]["rouge2"]
                rougeL_scores = model_data[model_data["rougeL"].notna()]["rougeL"]
                if not rouge1_scores.empty:
                    logger.info(f"    ROUGE-1:        avg={rouge1_scores.mean():.4f}")
                    logger.info(f"    ROUGE-2:        avg={rouge2_scores.mean():.4f}")
                    logger.info(f"    ROUGE-L:        avg={rougeL_scores.mean():.4f}")
                
                # BERTScore
                bert_f1_scores = model_data[model_data["bertscore_f1"].notna()]["bertscore_f1"]
                if not bert_f1_scores.empty:
                    logger.info(f"    BERTScore F1:   avg={bert_f1_scores.mean():.4f}")
    
    # Show sample of results for verification
    logger.info(f"\nSample results (first 9 rows):")
    logger.info(f"\n{df.head(9).to_string(index=False)}")


if __name__ == "__main__":
    main()