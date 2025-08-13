import math
import re
from typing import Callable, Dict, Optional
import random
from typing import List, Optional
from reward_helpers import (
    extract_sql,
    categorize_sql_error,
    jaccard_reward,
    check_sql_syntax,
    normalize_sql_aliases,
    evaluate_ngram_similarity,
    extract_schema_terms,
    extract_reasoning,
    execute_sql_with_timeout,
    eval_exec_match,
    extract_names_from_schema,
)
from func_timeout import func_timeout, FunctionTimedOut
from accelerate import Accelerator

accelerator = Accelerator()

from exec_sql import validate_response_structure

reasoning_start = "<think>"
reasoning_end   = "</think>"
solution_start  = "<answer>"
solution_end    = "</answer>"

# Regex pattern to match the format of reasoning and solution
MATCH_FORMAT = re.compile(
    rf"^[\s]*"                          # any leading whitespace
    rf"(?:{reasoning_start})?"         # OPTIONAL opening <think>
    rf".*?"                             # any content up to...
    rf"{reasoning_end}"                #   REQUIRED closing </think>
    rf"\s*"                             # optional space
    rf"{solution_start}(.+?){solution_end}"  # REQUIRED SQL block
    rf"[\s]*$"                         # any trailing whitespace
    , flags=re.DOTALL
)
# reward.py
# VERL custom reward for your Text-to-SQL GRPO setup.
# Adapted to your dataset columns:
# ['db_id','question','SQL','db_path','schema','difficulty_advanced',
#  'query_length','num_selects','results','num_results','dataset_source']
#
# Usage in VERL CLI/YAML:
#   reward.type=custom_function
#   reward.custom_reward_function.path=/abs/path/to/reward.py
#   reward.custom_reward_function.name=compute_score
#   reward.custom_reward_function.reward_kwargs='{...optional knobs...}'

from typing import Any, Dict, Optional, Tuple
import math
import re

# ---- your helpers (assumed available in PYTHONPATH) ----
from reward_helpers import (
    extract_sql,                # should extract between <answer>...</answer>, handle ```sql``` fences
    jaccard_reward,
    extract_reasoning,
    extract_names_from_schema,  # for schema-term matching bonus
    eval_exec_match,            # (db_path, pred_sql, gt_sql, ...)
)
from exec_sql import validate_response_structure  # checks <think>...</think> and <answer>...</answer>

# ----------------- constants -----------------
REASONING_START = "<think>"
REASONING_END   = "</think>"
SOLUTION_START  = "<answer>"
SOLUTION_END    = "</answer>"

# ----------------- utilities -----------------
def _extract_answer_and_reasoning(response: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Returns (final_answer_text, final_think_text)
    - final_answer_text includes the raw content within <answer>...</answer> (may contain ```sql``` fences).
    - final_think_text is the last <think> block's content.
    """
    # capture <think> ... </think>
    think_split = response.split(REASONING_END)
    final_think = None
    if len(think_split) > 1:
        # everything before the last </think>
        final_think = REASONING_END.join(think_split[:-1])
        # remove any leading <think> from the first chunk
        final_think = final_think.replace(REASONING_START, "", 1).strip()

    m = re.search(rf"{SOLUTION_START}(.*?){SOLUTION_END}", response, re.DOTALL)
    final_answer = m.group(1).strip() if m else None
    return final_answer, final_think


def _reasoning_steps_score(reasoning: Optional[str], schema_text: str) -> float:
    """
    Small shaping bonus (<= 0.5) encouraging structured, schema-aware thinking.
    """
    if not reasoning:
        return 0.0

    stopwords = {"the","a","an","is","are","of","and","to","in","on","for","with","by"}
    rlow = reasoning.lower()
    words = re.findall(r"\b\w+\b", rlow)
    lines = [ln for ln in reasoning.split("\n") if ln.strip()]

    # length
    len_score = 0.15 if len(words) >= 50 else 0.10 if len(words) >= 30 else 0.05 if len(words) >= 10 else 0.0
    # sql terms
    sql_terms = {"table","column","join","select","where","group by","order by","filter","aggregate","schema","database"}
    term_score = min(0.20, sum(1 for t in sql_terms if t in rlow) * 0.03)
    # structure
    structure_score = 0.15 if len(lines) >= 3 else 0.10 if len(lines) >= 2 else 0.0
    # stepwise cues
    step1 = re.compile(r"\b(step\s*1|first(ly)?|to begin|initial(ly)?|begin(ning)?)\b", re.I)
    step2 = re.compile(r"\b(step\s*2|second(ly)?|next(ly)?|then|subsequent(ly)?|final(ly)?|last(ly)?)\b", re.I)
    if step1.search(rlow) and step2.search(rlow):
        step_score = 0.15
    elif step1.search(rlow) or step2.search(rlow):
        step_score = 0.075
    else:
        step_score = 0.0
    # schema matches
    schema_terms = extract_names_from_schema(schema_text or "")
    reasoning_words = set(words) - stopwords
    match_score = min(0.25, 0.05 * len(schema_terms & reasoning_words))

    total = len_score + term_score + structure_score + step_score + match_score
    normalized = min(round((total / (0.15+0.20+0.15+0.15+0.25)) / 2, 4), 0.5)  # <= 0.5
    return normalized


def _map_ground_truth(gt: Dict[str, Any]) -> Dict[str, Any]:
    """
    Adapt to your dataset columns. Accepts both 'SQL' and 'gt_sql'.
    Expected keys after mapping:
      gt_sql (str), db_path (str), schema (str), question (str), difficulty_advanced (str)
    Passthrough: db_id, results, num_results, dataset_source, query_length, num_selects
    """
    mapped = {}
    # required
    mapped["gt_sql"] = gt.get("gt_sql") or gt.get("SQL") or ""
    mapped["db_path"] = gt.get("db_path") or ""
    mapped["schema"] = gt.get("schema") or ""
    mapped["question"] = gt.get("question") or ""
    mapped["difficulty_advanced"] = gt.get("difficulty_advanced") or "easy"

    # optional passthroughs (helpful for debugging/analysis)
    for k in ["db_id","results","num_results","dataset_source","query_length","num_selects"]:
        if k in gt:
            mapped[k] = gt[k]
    return mapped

# ----------------- VERL entrypoint -----------------
def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Optional[Dict[str, Any]] = None,
    *,
    # knobs (override via reward_kwargs)
    format_reward: float = 1.0,
    exec_reward: float = 2.0,
    acc_reward: float = 3.0,
    f1_full_credit: float = 0.95,
    f1_partial_credit: float = 0.50,
    limit_length: int = 2048,
    difficulty_weights: Optional[Dict[str, float]] = None,
) -> float:
    """
    Returns a float reward in [0, 1] for a single sample.
    - Assumes model output follows your FULL_OMNI_PROMPT:
      <think> ... </think><answer>```sql ... ```</answer>
    - Compares predicted SQL vs GT SQL by execution (eval_exec_match) + Jaccard on denotations.
    - Adds small bonuses for structured reasoning and concise answers.
    """
    # difficulty weights
    DIFF = {"easy": 1.0, "medium": 1.2, "hard": 1.5}
    if difficulty_weights:
        DIFF.update(difficulty_weights)

    gt = _map_ground_truth(ground_truth)
    gt_sql  = gt["gt_sql"]
    db_path = gt["db_path"]
    schema  = gt["schema"]
    question = gt["question"]
    diff = gt["difficulty_advanced"]
    weight = DIFF.get(diff, 1.0)

    # 1) Validate structure & extract SQL
    is_valid = validate_response_structure(solution_str)
    pred_sql = extract_sql(solution_str) if is_valid else None

    if not is_valid or not pred_sql or not gt_sql or not db_path:
        # Invalid or missing essentials → zero reward
        return 0.0

    # 2) Execute & compare
    try:
        exec_status, gt_denotation, pred_denotation = eval_exec_match(
            db_path, pred_sql, gt_sql,
            keep_distinct=False,
            progress_bar_for_each_datapoint=False,
            plug_value=False
        )
    except Exception:
        exec_status, gt_denotation, pred_denotation = "Unexecutable", None, None

    fmt_score  = format_reward
    exec_score = 0.0
    acc_score  = 0.0
    f1 = 0.0

    if exec_status == "Executed":
        exec_score = exec_reward
        f1 = jaccard_reward(gt_denotation, pred_denotation)
        if f1 >= f1_full_credit:
            acc_score = acc_reward
        elif f1 >= f1_partial_credit:
            acc_score = 0.0
        else:
            acc_score = 0.0
    else:
        exec_score = 0.0
        acc_score = 0.0

    # 3) Reasoning & length shaping (when at least partially aligned)
    length_score = 0.0
    reasoning_bonus = 0.0
    ans_text, think_text = _extract_answer_and_reasoning(solution_str)

    if f1 >= f1_partial_credit:
        reasoning_bonus = _reasoning_steps_score(think_text, schema)

    if acc_score > 0:
        # Encourage concise, correctly wrapped answers
        if not ans_text:
            ans_text = "N"
        if not think_text:
            think_text = "N"
        pos_len = len(think_text) + len(ans_text)
        sql_in_answer_sub = len(pred_sql) / max(1, len(ans_text))
        if pos_len <= limit_length:
            length_score = (pos_len / limit_length) * 0.5 + sql_in_answer_sub
        else:
            length_score = 0.5 + sql_in_answer_sub

    # 4) Compose and squash to [0, 1]
    raw = (fmt_score + exec_score + acc_score + min(length_score, 1.0) + reasoning_bonus) * weight
    # Sigmoid squashing: center ~3 for smoother gradients across regimes
    score = 1.0 / (1.0 + math.exp(- (raw - 3.0)))
    # Bound strictly
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return float(score)

from typing import List, Optional

def verify_sql(responses, answer, db_path) -> List[Optional[bool]]:
    """
    Verifies if predicted SQL is semantically correct by comparing execution results
    against ground-truth using the exact match result from eval_exec_match.
    """
    correctness = []

    for i in range(len(responses)):
        gt_sql = answer[i]
        model_output = responses[i]
        db_id = db_path[i]
        pred_sql = extract_sql(model_output)

        if not pred_sql:
            correctness.append(False)
            continue

        try:
            result, _, _ = eval_exec_match(db_id, pred_sql, gt_sql, keep_distinct=False, progress_bar_for_each_datapoint=False, plug_value=False)

            correct = result == 'Match'
            
            correctness.append(correct)
        except Exception:
            correctness.append(False)

    return correctness
  
def accuracy_reward_old(completions, answer, schema, question, db_path, **kwargs) -> list[Optional[float]]:
    FORMAT_REWARD=1
    EXEC_REWARD = 2
    ACC_REWARD = 3

    rewards = []
    responses = [completion if isinstance(completion, str) else completion[0].get("content", "") for completion in completions]

    for i in range(len(responses)):
        gt_sql = answer[i]
        model_output = responses[i]
        db_id = db_path[i]
        pred_sql = extract_sql(model_output)
        reward = 0.0

        if not pred_sql:
            rewards.append(0.0)
            continue

        is_valid = validate_response_structure(model_output)

        if not is_valid:
            rewards.append(0.0)
            continue

        format_score = FORMAT_REWARD if is_valid else -abs(FORMAT_REWARD)
        exec_score = 0
        acc_reward = 0
        try:
            exec_status, gt_denotation, pred_denotation = func_timeout(
                timeout=30,
                func=eval_exec_match,
                args=(db_id, pred_sql, gt_sql,),
                kwargs={
                    "keep_distinct":False, 
                    "progress_bar_for_each_datapoint":False, 
                    "plug_value":False
                    }
            )
        except FunctionTimedOut:
            exec_status = 'Unexecutable'
            print("Timed out SQL", pred_sql)

        if exec_status == 'Gold Error':
            exec_score = 0.0
            acc_reward = 0.0
        elif exec_status == 'Unexecutable':
            exec_score = -abs(EXEC_REWARD)
            acc_reward = 0.0
        elif exec_status == 'Executed':
            exec_score = EXEC_REWARD
            f1 = jaccard_reward(gt_denotation, pred_denotation)
            # acc_reward = f1
            if f1 > 0.99:
                acc_reward = ACC_REWARD
            else:
                acc_reward = -abs(ACC_REWARD)

        reward = format_score + exec_score + acc_reward

        if random.random() < 0.005:
            print("\n--- DEBUG PRINT ---")
            print("Question:", question[i])
            print("Predicted SQL:", pred_sql)
            print("Ground Truth SQL:", gt_sql)
            print("Predicted Result:", pred_denotation)
            print("Ground Truth Result:", gt_denotation)
            print("Reward:", reward)
            print("-------------------\n")

        # except Exception as e:
        #     if check_sql_syntax(pred_sql):
        #         reward = categorize_sql_error(str(e)) + 0.1
        #     else:
        #         reward = 0.0

            reward = min(reward / 4.0, 1.0)  # normalize errors too

            if random.random() < 0.01:
                print("\n--- DEBUG ERROR PRINT ---")
                print("Question:", question[i])
                print("Predicted SQL:", pred_sql)
                print("Ground Truth SQL:", gt_sql)
                print("Reward:", reward)
                print("error", str(e))
                print("-------------------\n")

        rewards.append(reward)

    return rewards

def extract_answer_and_reasoning(response):
    response = response.replace("<think>", "")
    parts = response.rsplit("</think>", 1)
    final_think = parts[0].strip() if len(parts) > 1 else None

    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, response, re.DOTALL))
    if not matches:
        return None, final_think

    final_answer = matches[-1].group(1).strip()
    return final_answer, final_think

def accuracy_reward(completions, answer, schema, question, db_path, difficulty_advanced, **kwargs) -> list[Optional[float]]:
    FORMAT_REWARD = 1
    EXEC_REWARD = 2
    ACC_REWARD = 3

    DIFFICULTY_WEIGHTS = {
        "easy": 1.0,
        "medium": 1.2,
        "hard": 1.5
    }

    rewards = []
    format_missing={
        'model_output':[]
    }
    pred_missing ={
        'model_output':[]
    }
    responses = [completion if isinstance(completion, str) else completion[0].get("content", "") for completion in completions]
    accelerator.print(f"Reward calc started for {str(len(responses))} completions")
    for i in range(len(responses)):
        gt_sql = answer[i]
        model_output = responses[i]
        db_id = db_path[i]
        pred_sql = extract_sql(model_output)
        schema_text = schema[i]
        diff = difficulty_advanced[i]
        weight = DIFFICULTY_WEIGHTS.get(diff, 1.0)

        reward = 0.0
        exec_status = "Not valid completion"
        if not pred_sql:
            pred_missing['model_output'].append(model_output)

        is_valid = validate_response_structure(model_output)

        if not is_valid:
            # accelerator.print("Not Valid response structure: ", model_output + "\n" + pred_sql)
            format_missing['model_output'].append(model_output)

        format_score=FORMAT_REWARD if is_valid else 0 #-abs(FORMAT_REWARD)
        exec_score=0
        acc_reward=0
        length_score=0
        f1=0
        reasoning_score=0
        if is_valid and pred_sql:
            try:
                exec_status, gt_denotation, pred_denotation = eval_exec_match(
                    db_id, pred_sql, gt_sql,keep_distinct=False, progress_bar_for_each_datapoint=False,plug_value=False
                )
            except Exception as e:
                accelerator.print(">>>>>some error in func check it: ", e)
                exec_status = 'Unexecutable'

            if exec_status == 'Gold Error':
                exec_score = 0.0
                acc_reward = 0.0
            elif exec_status == 'Unexecutable':
                # exec_score = -abs(EXEC_REWARD)
                exec_score = 0.0
                acc_reward = 0.0
            elif exec_status == 'Executed':
                exec_score = EXEC_REWARD
                f1 = jaccard_reward(gt_denotation, pred_denotation)
                if f1 > 0.95:
                    acc_reward = ACC_REWARD
                else:
                    # acc_reward = -abs(ACC_REWARD)
                    acc_reward = 0.0


            LIMIT_LENGTH = 2048
            answer_text, think_text = extract_answer_and_reasoning(response=model_output)
            if f1 > 0.5:
                reasoning_score = reasoning_steps_score(think_text, schema_text)
            if acc_reward > 0:
                if not answer_text:
                    answer_text = "N"
                if not think_text:
                    think_text = 'N'

                pos_length = len(think_text) + len(answer_text)

                if pos_length <= LIMIT_LENGTH:
                    sql_in_answer_sub_score = len(pred_sql) / len(answer_text)
                    length_sub_score = pos_length / LIMIT_LENGTH * 0.5
                    length_score = length_sub_score + sql_in_answer_sub_score
                    if random.random() < 0.002:
                        accelerator.print(f"[Length pos_length]: {pos_length}")
                        accelerator.print(f"[Length pred_sql]: {len(pred_sql)}")
                        accelerator.print(f"[Length answer_text]: {len(answer_text)}")
                else:
                    sql_in_answer_sub_score = len(pred_sql) / len(answer_text)
                    length_score = 0.5 + sql_in_answer_sub_score


        reward = format_score + exec_score + acc_reward + min(length_score, 1.0) + reasoning_score

        reward = reward * weight # Scale reward by difficulty

        if random.random() < 0.03:
            accelerator.print("\n--- DEBUG EXECUTION PRINT ---")
            accelerator.print("Question:", question[i])
            accelerator.print("Model output:", model_output)
            accelerator.print("Ground Truth SQL:", gt_sql)
            accelerator.print("reward:", reward)
            accelerator.print("Status", exec_status)
            accelerator.print("acc_reward", acc_reward)
            accelerator.print("-------------------\n")

        rewards.append(reward)

    accelerator.print(f"\n[DEBUG] Total invalid response structures: {len(format_missing.get('model_output',[]))} out of {len(rewards)}\n")
    accelerator.print(f"\n[DEBUG] Total pred missing response: {len(pred_missing.get('model_output',[]))} out of {len(rewards)}\n")
    # accelerator.print(f"\n[DEBUG] Sample invalid response: {format_missing.get('model_output') and format_missing['model_output'][0] or '<none>'}\n")
    # accelerator.print(f"\n[DEBUG] Sample pred missing response: {pred_missing.get('model_output') and pred_missing['model_output'][0] or '<none>'}\n")

    return rewards

def format_reward(completions,**kwargs) -> list[float]:
    """Reward function that checks if the reasoning process is enclosed within <think> and </think> tags, while the final answer is enclosed within <answer> and </answer> tags."""
    rewards: list[float] = []
    for completion in completions:
        text = completion if isinstance(completion, str) else completion[0].get("content", "")
        rewards.append(1 if MATCH_FORMAT.match(text) else -abs(1))
    return rewards

def tag_count_reward(completions, **kwargs) -> list[float]:
    """Reward function that checks if we produce the desired number of think and answer tags associated with `format_reward()`.

    Adapted from: https://gist.github.com/willccbb/4676755236bb08cab5f4e54a0475d6fb#file-grpo_demo-py-L90
    """

    def count_tags(text: str) -> float:
        count = 0.0
        if text.count("<think>\n") == 1:
            count += 0.125
        if text.count("\n</think>\n") == 1:
            count += 0.250
        if text.count("\n<answer>\n") == 1:
            count += 0.250
        if text.count("\n</answer>") == 1:
            count += 0.250
        return count

    contents = [completion if isinstance(completion, str) else completion[0].get("content", "") for completion in completions]
    return [count_tags(c) for c in contents]

def ngram_similarity_reward(completions, answer, **kwargs):
    rewards = []
    responses = [completion if isinstance(completion, str) else completion[0].get("content", "") for completion in completions]

    for i in range(len(responses)):
        model_output = responses[i]
        gold_sql = answer[i]
        gen_sql = extract_sql(model_output)


        if not gen_sql or not gold_sql:
            rewards.append(0.0)
            continue

        # Normalize aliases
        gen_sql_norm = normalize_sql_aliases(gen_sql)
        gold_sql_norm = normalize_sql_aliases(gold_sql)

        jaccard_similarity = evaluate_ngram_similarity(gen_sql_norm.replace("\n", " "), gold_sql_norm.replace("\n", " "))
        rewards.append(jaccard_similarity * 1.0)

    return rewards


import re

def reasoning_steps_score(reasoning: str, schema: str) -> float:
    stopwords = {"the", "a", "an", "is", "are", "of", "and", "to", "in", "on", "for", "with", "by"}

    if not reasoning:
        return 0.0

    reasoning_lower = reasoning.lower()
    words = re.findall(r'\b\w+\b', reasoning_lower)
    lines = [line for line in reasoning.split("\n") if line.strip()]

    reward_components = {}

    # --- 1. Length Score ---
    len_score = 0.15 if len(words) >= 50 else 0.10 if len(words) >= 30 else 0.05 if len(words) >= 10 else 0.0
    reward_components['length'] = len_score

    # --- 2. SQL Terms Score ---
    sql_terms = {"table", "column", "join", "select", "where", "group by", "order by", 
                 "filter", "aggregate", "schema", "database"}
    term_count = sum(1 for term in sql_terms if term in reasoning_lower)
    term_score = min(0.20, term_count * 0.03)
    reward_components['terms'] = term_score

    # --- 3. Structure Score (line breaks) ---
    structure_score = 0.15 if len(lines) >= 3 else 0.10 if len(lines) >= 2 else 0.0
    reward_components['structure'] = structure_score

    # --- 4. Stepwise Cues Score ---
    step1_patterns = re.compile(r'\b(step\s*1|first(ly)?|to begin|start(ing)? with|initial(ly)?|begin(ning)?|the first step)\b', re.IGNORECASE)
    step2_patterns = re.compile(r'\b(step\s*2|second(ly)?|next(ly)?|then|subsequent(ly)?|proceed(ing)? to|follow(ing)? that|the next step|final(ly)?|last(ly)?)\b', re.IGNORECASE)

    if step1_patterns.search(reasoning_lower) and step2_patterns.search(reasoning_lower):
        step_score = 0.15
    elif step1_patterns.search(reasoning_lower) or step2_patterns.search(reasoning_lower):
        step_score = 0.075
    else:
        step_score = 0.0
    reward_components['stepwise'] = step_score

    # --- 5. Schema Term Matching Score ---
    schema_terms = extract_names_from_schema(schema)
    reasoning_words = set(words) - stopwords
    schema_matches = schema_terms & reasoning_words
    match_score = min(0.25, 0.05 * len(schema_matches))
    reward_components['schema_match'] = match_score

    # --- Final Scoring ---
    total_reward = sum(reward_components.values())
    max_possible_reward = sum([0.15, 0.20, 0.15, 0.15, 0.25])  # max of each component
    normalized_reward = round((total_reward / max_possible_reward)/2, 4)

    return min(normalized_reward, 0.5)


def reasoning_steps_reward(prompts, completions, answer, schema, question, **kwargs) -> list[float]:
    rewards = []
    stopwords = {"the", "a", "an", "is", "are", "of", "and", "to", "in", "on", "for", "with", "by"}
    responses = [completion if isinstance(completion, str) else completion[0].get("content", "") for completion in completions]

    for i, completion in enumerate(responses):
        reasoning = extract_reasoning(completion)
        reward_components = {}

        if not reasoning:
            rewards.append(0.0)
            continue

        reasoning_lower = reasoning.lower()
        words = reasoning.split()
        lines = [line for line in reasoning.split("\n") if line.strip()]

        # Length-based score
        len_score = 0.15 if len(words) >= 50 else 0.10 if len(words) >= 30 else 0.05 if len(words) >= 10 else 0.0
        reward_components['length'] = len_score

        # SQL terms usage
        sql_terms = ["table", "column", "join", "select", "where",
                        "group by", "order by", "filter", "aggregate", "schema", "database"]
        term_count = sum(1 for term in sql_terms if term in reasoning_lower)
        term_score = min(0.20, term_count * 0.03)
        reward_components['terms'] = term_score

        # Structure (line breaks)
        structure_score = 0.15 if len(lines) >= 3 else 0.10 if len(lines) >= 2 else 0.0
        reward_components['structure'] = structure_score

        # Stepwise reasoning cues
        step_score = 0.0
        step1_patterns = re.compile(
            r'\b(step\s*1|first(ly)?|to begin|start(ing)? with|initial(ly)?|begin(ning)?|the first step)\b',
            re.IGNORECASE
        )
        step2_patterns = re.compile(
            r'\b(step\s*2|second(ly)?|next(ly)?|then|subsequent(ly)?|proceed(ing)? to|follow(ing)? that|the next step|final(ly)?|last(ly)?)\b',
            re.IGNORECASE
        )
        if step1_patterns.search(reasoning_lower) and step2_patterns.search(reasoning_lower):
            step_score = 0.15
        elif step1_patterns.search(reasoning_lower) or step2_patterns.search(reasoning_lower):
            step_score = 0.075
        else:
            step_score = 0

        reward_components['stepwise'] = step_score

        # Match with schema terms or answer terms
        schema_terms = extract_schema_terms(schema[i])
        # answer_terms = set(re.findall(r'\b\w+\b', answer[i].lower()))
        reasoning_words = set(re.findall(r'\b\w+\b', reasoning_lower)) - stopwords
        schema_matches = schema_terms & reasoning_words
        # answer_matches = answer_terms & reasoning_words
        match_score = min(0.25, 0.05 * len(schema_matches))#+ 0.05 * len(answer_matches)
        reward_components['schema_answer_match'] = match_score
        
        total_reward = sum(reward_components.values())
        normalized_reward = round(total_reward / 0.85, 4)  # scale to 1.0
        rewards.append(min(normalized_reward, 1.0))
    
    return rewards

def len_reward(completions: list[Dict[str, str]], answer: list[str], db_path: list[str], **kwargs) -> float:
    """Compute length-based rewards to discourage overthinking and promote token efficiency.

    Taken from the Kimi 1.5 tech report: https://arxiv.org/abs/2501.12599

    Args:
        completions: List of model completions
        solution: List of ground truth solutions

    Returns:
        List of rewards where:
        - For correct answers: reward = 0.5 - (len - min_len)/(max_len - min_len)
        - For incorrect answers: reward = min(0, 0.5 - (len - min_len)/(max_len - min_len))
    """
    responses = [completion if isinstance(completion, str) else completion[0].get("content", "") for completion in completions]

    # First check correctness of answers
    correctness = verify_sql(responses, answer, db_path)
    # Calculate lengths
    lengths = [len(content) for content in responses]
    min_len = min(lengths)
    max_len = max(lengths)

    # If all responses have the same length, return zero rewards
    if max_len == min_len:
        return [0.0] * len(completions)

    rewards = []
    for length, is_correct in zip(lengths, correctness):
        lambda_val = 0.5 - (length - min_len) / (max_len - min_len)

        if is_correct:
            reward = lambda_val
        else:
            reward = min(0, lambda_val)

        rewards.append(float(reward))

    return rewards

def get_cosine_scaled_reward(
        min_value_wrong: float = -1.0,
        max_value_wrong: float = -0.5,
        min_value_correct: float = 0.5,
        max_value_correct: float = 1.0,
        max_len: int = 1000,
):
    def cosine_scaled_reward(completions, answer, db_path, **kwargs):
        """Reward function that scales based on completion length using a cosine schedule.

        Shorter correct solutions are rewarded more than longer ones.
        Longer incorrect solutions are penalized less than shorter ones.

        Args:
            completions: List of model completions
            solution: List of ground truth solutions

        This function is parameterized by the following arguments:
            min_value_wrong: Minimum reward for wrong answers
            max_value_wrong: Maximum reward for wrong answers
            min_value_correct: Minimum reward for correct answers
            max_value_correct: Maximum reward for correct answers
            max_len: Maximum length for scaling
        """
        responses = [completion if isinstance(completion, str) else completion[0].get("content", "") for completion in completions]

        rewards = []
        correctness = verify_sql(responses, answer, db_path)

        for content, is_correct in zip(responses, correctness):
            gen_len = len(content)

            # Apply cosine scaling based on length
            progress = gen_len / max_len
            cosine = math.cos(progress * math.pi)

            if is_correct:
                min_value = min_value_correct
                max_value = max_value_correct
            else:
                # Swap min/max for incorrect answers
                min_value = max_value_wrong
                max_value = min_value_wrong

            reward = min_value + 0.5 * (max_value - min_value) * (1.0 + cosine)
            rewards.append(float(reward))

        return rewards

    return cosine_scaled_reward

def get_repetition_penalty_reward(ngram_size: int, max_penalty: float):
    """
    Computes N-gram repetition penalty as described in Appendix C.2 of https://arxiv.org/abs/2502.03373.
    Reference implementation from: https://github.com/eddycmu/demystify-long-cot/blob/release/openrlhf/openrlhf/reward/repetition.py

    Args:
    ngram_size: size of the n-grams
    max_penalty: Maximum (negative) penalty for wrong answers
    """
    if max_penalty > 0:
        raise ValueError(f"max_penalty {max_penalty} should not be positive")

    def zipngram(text: str, ngram_size: int):
        words = text.lower().split()
        return zip(*[words[i:] for i in range(ngram_size)])

    def repetition_penalty_reward(completions, **kwargs) -> float:
        """
        reward function the penalizes repetitions
        ref implementation: https://github.com/eddycmu/demystify-long-cot/blob/release/openrlhf/openrlhf/reward/repetition.py

        Args:
            completions: List of model completions
        """

        contents = [extract_reasoning(completion) if isinstance(completion, str) else completion[0].get("content", "") for completion in completions]
        rewards = []
        for completion in contents:
            if completion == "":
                rewards.append(0.0)
                continue
            if len(completion.split()) < ngram_size:
                rewards.append(0.0)
                continue

            ngrams = set()
            total = 0
            for ng in zipngram(completion, ngram_size):
                ngrams.add(ng)
                total += 1

            scaling = 1 - len(ngrams) / total
            reward = scaling * max_penalty
            rewards.append(reward)
        return rewards

    return repetition_penalty_reward
