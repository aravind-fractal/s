import sqlite3
from func_timeout import func_timeout, FunctionTimedOut
import sys
from reward_helpers import extract_sql, jaccard_reward, postprocess
from parse import get_all_preds_for_execution, remove_distinct


def replace_cur_year(query: str) -> str:
    return re.sub(
        "YEAR\s*\(\s*CURDATE\s*\(\s*\)\s*\)\s*", "2020", query, flags=re.IGNORECASE
    )

def execute_sql(data_idx, db_file, sql):
    try:
        sql = replace_cur_year(sql)
        conn = sqlite3.connect(db_file)
        cursor = conn.cursor()
        conn.execute("BEGIN TRANSACTION;")
        cursor.execute(sql)
        execution_res = frozenset(cursor.fetchall())
        conn.rollback()
        conn.close()
        return data_idx, db_file, sql, execution_res, 1
    except Exception as e:
        print(f"Error executing SQL: {e}")
        conn.rollback()
        conn.close()
        return data_idx, db_file, sql, None, 0

def execute_sql_wrapper(data_idx, db_file, sql, timeout, output_str):
    try:
        res = func_timeout(timeout, execute_sql, args=(data_idx, db_file, sql))
    except KeyboardInterrupt:
        sys.exit(0)
    except FunctionTimedOut:
        print(f"Data index:{data_idx}\nSQL:\n{sql}\nTime Out!")
        print("-"*30)
        res = (data_idx, db_file, sql, None, 0)
    except Exception as e:
        print(f"Error executing SQL: {e}")
        res = (data_idx, db_file, sql, None, 0)

    # Append the output to the tuple
    if isinstance(res, tuple):
        res = res + (output_str,)
        
    return res

import multiprocessing as mp
from typing import Optional
from pathlib import Path

from datasets.utils.py_utils import multiprocess 
from time import perf_counter
import json 
import re


def validate_response_structure_old(completion: str) -> tuple[str | None, bool]:
    """
    Validates the structure of the model's response.
    Checks for presence and correct order of <think>...</think><answer>...</answer> tags.
    Returns a tuple of extracted SQL and validation status.
    """
    if not completion or not isinstance(completion, str):
        return None, False

    validation_passed = True

    tags = {
        'think_start': ('<think>', 1),
        'think_end': ('</think>', 1),
        'answer_start': ('<answer>', 1),
        'answer_end': ('</answer>', 1)
    }

    positions = {}
    for tag_name, (tag_str, expected_count) in tags.items():
        pattern = re.escape(tag_str)
        matches = list(re.finditer(pattern, completion, re.IGNORECASE))
        count = len(matches)
        positions[tag_name] = matches[0].start() if matches else -1
        if count != expected_count:
            validation_passed = False

    if all(pos >= 0 for pos in positions.values()):
        if (positions['think_start'] >= positions['think_end'] or
            positions['think_end'] >= positions['answer_start'] or
            positions['answer_start'] >= positions['answer_end']):
            validation_passed = False
    else:
        validation_passed = False

    pred_sql = None
    if validation_passed:
        try:
            pred_sql = extract_sql(completion)
            if not pred_sql or not pred_sql.strip():
                validation_passed = False
        except Exception:
            validation_passed = False

    return pred_sql, validation_passed

def validate_response_structure(completion: str) -> tuple[str | None, bool]:
    """
    Validates the structure of the model's response.
    <think> is optional, but </think>, <answer>, and </answer> must be present exactly once.
    Returns a tuple of extracted SQL and validation status.
    """
    if not completion or not isinstance(completion, str):
        return False

    validation_passed = True

    # Required tags and their expected counts
    required_tags = {
        'think_end': ('</think>', 1),
        'answer_start': ('<answer>', 1),
        'answer_end': ('</answer>', 1)
    }

    # Optional opening <think> tag
    optional_tag = ('think_start', '<think>')

    positions = {}

    # Check required tags
    for tag_name, (tag_str, expected_count) in required_tags.items():
        pattern = re.escape(tag_str)
        matches = list(re.finditer(pattern, completion, re.IGNORECASE))
        count = len(matches)
        positions[tag_name] = matches[0].start() if matches else -1
        if count != expected_count:
            validation_passed = False

    # Check optional <think> opening tag (at most one)
    tag_name, tag_str = optional_tag
    matches = list(re.finditer(re.escape(tag_str), completion, re.IGNORECASE))
    if len(matches) > 1:
        validation_passed = False
    positions[tag_name] = matches[0].start() if matches else -1

    # Check tag order if validation still passed
    if validation_passed:
        if (positions['think_start'] != -1 and positions['think_start'] >= positions['think_end']):
            validation_passed = False
        if positions['think_end'] >= positions['answer_start'] or positions['answer_start'] >= positions['answer_end']:
            validation_passed = False

    # Extract SQL if valid
    # pred_sql = None
    # if validation_passed:
    #     try:
    #         pred_sql = extract_sql(completion)
    #         if not pred_sql or not pred_sql.strip():
    #             validation_passed = False
    #     except Exception:
    #         validation_passed = False

    return validation_passed

# def calculate_reward_parallel(db_files, completions, references, questions, num_cpus=32, timeout=30, n_agent: Optional[int] = None, log_dir: Optional[str] = None):
#     """
#     Calculate rewards in parallel for SynSQL.
    
#     Args:
#         db_files: List of database files to execute the SQL queries.
#         completions: List of model outputs containing the SQL solutions.
#         references: List of ground truth SQL queries.
#         num_cpus: Number of CPU cores to use for parallel processing.
#         timeout: Timeout for each SQL execution.

#     Returns:
#         List of rewards for each completion.
#     """
#     if log_dir:
#         assert n_agent is not None, "n_agent must be provided for logging"
#     start = perf_counter()
#     print(f"synsql_utils::calculate_reward_parallel: calculating {len(completions)} rewards", flush=True)

#     # serial filter for format reward
#     rewards = [0.0] * len(completions)
#     num_comparisons = 0
#     to_execute = []
    
#     # serially filter for format reward
#     for i, output in enumerate(completions):
#         pred_sql, is_valid = validate_response_structure(output)
#         if not is_valid:
#             rewards[i] = -1.0
#         else:
#             num_comparisons += 1
#             pred_sql, ground_sql = postprocess(pred_sql), postprocess(references[i])
#             pred_sql, ground_sql = remove_distinct(pred_sql), remove_distinct(ground_sql)
#             to_execute.append((i, db_files[i], pred_sql, timeout, output)) # data_idx, db_file, sql, timeout, output_str
#             to_execute.append((i, db_files[i], ground_sql, timeout, output))
    
#     if len(to_execute) == 0:
#         print(f"[DEBUG]: All format wrong, completions: {completions[0]}")
        
#     # parallely execute for correctness reward
#     exec_start = perf_counter()
#     print(f"synsql_utils::calculate_reward_parallel: executing {len(to_execute)} SQL statements in parallel", flush=True)
#     # NOTE (sumanthrh): We use mp context instead of the global context to avoid changing the default start method
#     # this can affect dataloading code since PyTorch uses fork by default.
#     ctx = mp.get_context("spawn")
#     with ctx.Pool(processes=num_cpus) as pool:
#         results = pool.starmap(execute_sql_wrapper, to_execute)
#     exec_end = perf_counter()
#     print(f"synsql_utils::calculate_reward_parallel: executed {len(to_execute)} SQL statements in {exec_end - exec_start:.2f} seconds", flush=True)

#     # evaluate the results
#     # NOTE(shu): for printing purpose 
#     correct_examples = []
#     wrong_examples = [] 
#     for i in range(num_comparisons):
#         idx, _, p_sql, pred_results, _, pred_completion = results[i * 2]
#         _, _, g_sql, gt_results, _, _ = results[i * 2 + 1]

#         if pred_results is not None and gt_results is not None:
#             f1 = jaccard_reward(g_sql, p_sql)
#             rewards[idx] = f1 * 2.0 # boost reward
#             if f1 > 0.99:
#                 correct_examples.append((idx, p_sql, g_sql, pred_completion))
#             else:
#                 wrong_examples.append((idx, p_sql, g_sql, pred_completion))
#         else:
#             rewards[idx] = 0.0
#             wrong_examples.append((idx, p_sql, g_sql, pred_completion))
        
#         # if pred_results is not None and gt_results is not None and pred_results == gt_results:
#         #     rewards[idx] = 1.0
#         #     correct_examples.append((idx, p_sql, g_sql, pred_completion))
#         #     # print(f"[DEBUG-SHU-EXECUTE]: CORRECT, SQL is {p_sql}", flush=True)
#         # else:
#         #     rewards[idx] = 0.0
#         #     wrong_examples.append((idx, p_sql, g_sql, pred_completion))
#         #     # print(f"[DEBUG-SHU-EXECUTE]: WRONG, SQL is {p_sql}, \nGOLD SQL is {g_sql}", flush=True)
    
#     # log to directory
#     if log_dir is not None:
#         log_dir = Path(log_dir)
#         log_dir.mkdir(parents=True, exist_ok=True)
#         for index in range(len(completions)):
#             traj_file = log_dir / f"traj_{index}.json"
#             traj_data = {"completion": completions[index], "db_file": db_files[index], "reference": references[index], "reward": rewards[index], "question": questions[index]}
#             with open(traj_file, "w") as f:
#                 json.dump(traj_data, f, default=lambda x: str(x))

#     end = perf_counter()
#     print(f"synsql_utils::calculate_reward_parallel: calculated {len(completions)} rewards in {end - start:.2f} seconds", flush=True)
#     return rewards


import json
import sqlite3
import multiprocessing as mp
from pathlib import Path
from time import perf_counter
from typing import Optional
from accelerate import Accelerator

from concurrent.futures import ThreadPoolExecutor

accelerator = Accelerator()

def calculate_reward_parallel(
    db_files,
    completions,
    references,
    questions,
    num_cpus=32,
    timeout=30,
    n_agent: Optional[int] = None,
    log_dir: Optional[str] = None
):
    """
    Calculate rewards in parallel for SynSQL.

    Args:
        db_files: List of database files to execute the SQL queries.
        completions: List of model outputs containing the SQL solutions.
        references: List of ground truth SQL queries.
        questions: List of questions.
        num_cpus: Number of CPU cores to use for parallel processing.
        timeout: Timeout for each SQL execution.
        n_agent: Number of agents (required if log_dir is provided).
        log_dir: Path to directory for logging results.

    Returns:
        List of rewards for each completion.
    """
    # If logging is enabled, ensure n_agent is provided.
    if log_dir:
        assert n_agent is not None, "n_agent must be provided for logging"

    # Only the local main process should do heavy parallel computation.
    if not accelerator.is_local_main_process:
        accelerator.print("Skipping reward calculation on non-main process.")
        return [0.0] * len(completions)

    start = perf_counter()
    accelerator.print(f"synsql_utils::calculate_reward_parallel: calculating {len(completions)} rewards")

    # Serial filter for format reward.
    rewards = [0.0] * len(completions)
    num_comparisons = 0
    to_execute = []

    for i, output in enumerate(completions):
        pred_sql, is_valid = validate_response_structure(output)
        if not is_valid:
            rewards[i] = -1.0
        else:
            num_comparisons += 1
            pred_sql = postprocess(pred_sql)
            ground_sql = postprocess(references[i])
            pred_sql = remove_distinct(pred_sql)
            ground_sql = remove_distinct(ground_sql)
            # Append both predicted and ground truth queries to execution list.
            to_execute.append((i, db_files[i], pred_sql, timeout, output))
            to_execute.append((i, db_files[i], ground_sql, timeout, output))

    if len(to_execute) == 0:
        accelerator.print(f"[DEBUG]: All format wrong, completions: {completions[0]}")

    # Execute SQL statements in parallel.
    exec_start = perf_counter()
    accelerator.print(f"synsql_utils::calculate_reward_parallel: executing {len(to_execute)} SQL statements in parallel")
    # NOTE: We use a spawn context to avoid conflicts with libraries like PyTorch.
    # ctx = mp.get_context("spawn")
    with ThreadPoolExecutor(max_workers=num_cpus) as executor:
        futures = [executor.submit(execute_sql_wrapper, *args) for args in to_execute]
        results = []
        for future in futures:
            try:
                results.append(future.result(timeout=timeout + 10))  # Add buffer
            except TimeoutError:
                accelerator.print("Task timed out - using default reward")
                results.append((None, None, None, None, 0, "Timeout"))    
    exec_end = perf_counter()
    accelerator.print(f"synsql_utils::calculate_reward_parallel: executed {len(to_execute)} SQL statements in {exec_end - exec_start:.2f} seconds")

    # Evaluate the results.
    correct_examples = []
    wrong_examples = []
    for i in range(num_comparisons):
        # Each comparison has two results: one for predicted SQL and one for ground truth.
        idx, _, p_sql, pred_results, _, pred_completion = results[i * 2]
        _, _, g_sql, gt_results, _, _ = results[i * 2 + 1]

        if pred_results is not None and gt_results is not None:
            f1 = jaccard_reward(g_sql, p_sql)
            rewards[idx] = f1 * 2.0  # boost reward
            if f1 > 0.99:
                correct_examples.append((idx, p_sql, g_sql, pred_completion))
            else:
                wrong_examples.append((idx, p_sql, g_sql, pred_completion))
        else:
            rewards[idx] = 0.0
            wrong_examples.append((idx, p_sql, g_sql, pred_completion))
    
    # Log results to directory (only in main process).
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        for index in range(len(completions)):
            traj_file = log_dir / f"traj_{index}.json"
            traj_data = {
                "completion": completions[index],
                "db_file": db_files[index],
                "reference": references[index],
                "reward": rewards[index],
                "question": questions[index]
            }
            with open(traj_file, "w") as f:
                json.dump(traj_data, f, default=lambda x: str(x))

    end = perf_counter()
    accelerator.print(f"synsql_utils::calculate_reward_parallel: calculated {len(completions)} rewards in {end - start:.2f} seconds")
    return rewards