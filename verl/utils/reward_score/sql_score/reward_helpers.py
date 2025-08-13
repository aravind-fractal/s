import re
from collections import Counter
import sqlglot
import sqlite3
from multiprocessing import Process, Queue
import traceback
import queue  # stdlib queue, not multiprocessing

# Extracts SQL from text
def extract_sql_old(text: str) -> str:
    """
    Extracts SQL from the given text. The function looks for SQL code blocks
    enclosed in <answer> tags or ```sql code blocks. It also removes any sql comments"""
    if not text:
        return ""

    # filtered_text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    parts = text.rsplit("</think>", 1)
    filtered_text = parts[-1].strip() if len(parts) > 1 else text

    # Check for <sql> tags first
    match = re.search(r"<answer>(.*?)</answer>", filtered_text, re.IGNORECASE | re.DOTALL)
    if match:
        sql = match.group(1).strip()
        sql = re.sub(r"^\s*--.*?\n", "", sql)
        sql = re.sub(r"\n--.*?\s*$", "", sql)
        return sql.strip()
    
    # Check for ```sql code blocks
    match = re.search(r"```sql\s*(.*?)\s*```", filtered_text, re.IGNORECASE | re.DOTALL)
    if match:
        sql = match.group(1).strip()
        sql = re.sub(r"^\s*--.*?\n", "", sql)
        sql = re.sub(r"\n--.*?\s*$", "", sql)
        return sql.strip()
    
    # Check for <sql> tags first
    match = re.search(r"<answer>(.*?)</answer>", text, re.IGNORECASE | re.DOTALL)
    if match:
        sql = match.group(1).strip()
        sql = re.sub(r"^\s*--.*?\n", "", sql)
        sql = re.sub(r"\n--.*?\s*$", "", sql)
        return sql.strip()
    
    # Check for ```sql code blocks
    match = re.search(r"```sql\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    if match:
        sql = match.group(1).strip()
        sql = re.sub(r"^\s*--.*?\n", "", sql)
        sql = re.sub(r"\n--.*?\s*$", "", sql)
        return sql.strip()

    return text

def extract_sql_old(text: str) -> str:
    """
    Extracts SQL from the given text. Prioritizes SQL inside <answer> or ```sql blocks.
    Removes SQL comments. Looks after </think> tag but can fallback to full text.
    """
    if not text:
        return ""

    def find_sql_block(source: str) -> str | None:
        match = re.search(r"<answer>(.*?)</answer>", source, re.IGNORECASE | re.DOTALL)
        if match:
            answer = match.group(1).strip()
            inner = re.search(r"```sql\s*(.*?)\s*```", answer, re.IGNORECASE | re.DOTALL)
            sql = inner.group(1) if inner else answer
            return re.sub(r"--.*", "", sql).strip()

        match = re.search(r"```sql\s*(.*?)\s*```", source, re.IGNORECASE | re.DOTALL)
        if match:
            sql = match.group(1)
            return re.sub(r"--.*", "", sql).strip()

        return None

    # First try filtered part after </think>
    parts = text.rsplit("</think>", 1)
    filtered_text = parts[-1].strip() if len(parts) > 1 else text

    sql = find_sql_block(filtered_text)
    if sql:
        return sql

    # Fallback to full original text
    sql = find_sql_block(text)
    return sql if sql else text

def extract_sql(text: str) -> str:
    """
    Extracts SQL from the given text. Prioritizes SQL inside <answer> or ```sql blocks.
    Removes SQL comments. Looks after </think> tag but can fallback to full text.
    """
    if not text:
        return ""

    def find_sql_block(source: str) -> str | None:
        # First priority: SQL inside <answer> tags
        match = re.search(r"<answer>(.*?)</answer>", source, re.IGNORECASE | re.DOTALL)
        if match:
            answer = match.group(1).strip()
            
            # Look for SQL code block inside answer
            inner = re.search(r"```sql\s*(.*?)\s*```", answer, re.IGNORECASE | re.DOTALL)
            if inner:
                sql = inner.group(1).strip()
                if sql:  # Only return if non-empty
                    return remove_sql_comments(sql)
            
            # If no SQL block found in answer, treat entire answer as potential SQL
            # but only if it looks like SQL (contains common SQL keywords)
            if looks_like_sql(answer):
                return remove_sql_comments(answer)

        # # Second priority: SQL code blocks anywhere in source
        # match = re.search(r"```sql\s*(.*?)\s*```", source, re.IGNORECASE | re.DOTALL)
        # if match:
        #     sql = match.group(1).strip()
        #     if sql:  # Only return if non-empty
        #         return remove_sql_comments(sql)

        return None

    def remove_sql_comments(sql: str) -> str:
        """Remove SQL comments more robustly"""
        if not sql:
            return ""
        
        lines = []
        for line in sql.split('\n'):
            # Remove single-line comments but preserve strings
            # This is a simplified approach - a full parser would be more robust
            in_string = False
            quote_char = None
            comment_pos = -1
            
            for i, char in enumerate(line):
                if not in_string and char in ('"', "'"):
                    in_string = True
                    quote_char = char
                elif in_string and char == quote_char:
                    # Check if it's escaped
                    if i == 0 or line[i-1] != '\\':
                        in_string = False
                        quote_char = None
                elif not in_string and line[i:i+2] == '--':
                    comment_pos = i
                    break
            
            if comment_pos >= 0:
                line = line[:comment_pos]
            
            lines.append(line.rstrip())
        
        return '\n'.join(lines).strip()

    def looks_like_sql(text: str) -> bool:
        """Basic heuristic to check if text looks like SQL"""
        if not text:
            return False
        
        sql_keywords = ['SELECT', 'FROM', 'WHERE', 'INSERT', 'UPDATE', 'DELETE', 
                       'CREATE', 'ALTER', 'DROP', 'JOIN', 'GROUP BY', 'ORDER BY']
        
        text_upper = text.upper()
        return any(keyword in text_upper for keyword in sql_keywords)

    # First try filtered part after </think>
    parts = text.rsplit("</think>", 1)
    if len(parts) > 1:
        filtered_text = parts[-1].strip()
        if filtered_text:  # Only proceed if there's content after </think>
            sql = find_sql_block(filtered_text)
            if sql:
                return sql

    # Fallback to full original text
    sql = find_sql_block(text)
    if sql:
        return sql
    
    # Final fallback - return empty string instead of original text
    # since returning the full text when no SQL is found seems unexpected
    return ""

def categorize_sql_error(error_msg: str) -> float:
    """
    Categorizes SQL error messages into different categories based on their content and retuns a score.
    """
    if not error_msg:
        return 0.0
    error_lower = error_msg.lower()

    if "syntax error" in error_lower:
        return 0.0
    if "no such table" in error_lower:
        return 0.0
    if "no such column" in error_lower:
        return 0.1
    if "ambiguous column" in error_lower:
        return 0.2
    if "datatype mismatch" in error_lower:
        return 0.15
    if "constraint failed" in error_lower or "constraint violation" in error_lower:
        return 0.1
    if "no such function" in error_lower:
        return 0.05
    if "too many terms in compound select" in error_lower:
        return 0.0
    if "subquery returned more than 1 row" in error_lower:
        return 0.1
    
    return 0.0

def jaccard_reward(rows1, rows2) -> float:
    """
    Compute Jaccard similarity between two DataFrames, ignoring row/column order and column names.
    Compares only the set of stringified values.
    """
    if rows1 is None or rows2 is None:
        return 0.0

    try:
        def flatten_values(rows):
            return Counter(str(val) for row in rows for val in row)

        ctr1 = flatten_values(rows1)
        ctr2 = flatten_values(rows2)

        intersection = sum(min(ctr1[x], ctr2[x]) for x in ctr1.keys() | ctr2.keys())
        union = sum((ctr1 | ctr2).values())

        return intersection / union if union > 0 else 1.0
    except Exception as e:
        print("Error computing Jaccard reward:", e)
        return 0.0

def check_sql_syntax(predicted_sql: str) -> float:
    try:
        sqlglot.parse_one(predicted_sql)
        return True  # Syntax is valid
    except Exception as e:
        return False

def normalize_sql_aliases(sql) -> str:
    """
    Replace table aliases (e.g., 'AS t1', 'AS c', etc.) with a standard placeholder (e.g., AS TBL1, TBL2, ...)
    Used in N-Gram similarity calculation
    """
    alias_map = {}
    alias_pattern = re.compile(r'\bAS\s+(\w+)', re.IGNORECASE)
    alias_counter = 1

    # Replace aliases and build map
    def replace_alias(match):
        nonlocal alias_counter
        alias = match.group(1)
        new_alias = f"TBL{alias_counter}"
        alias_map[alias] = new_alias
        alias_counter += 1
        return f"AS {new_alias}"

    # Replace alias definitions
    sql = alias_pattern.sub(replace_alias, sql)

    # Replace alias references (e.g., alias.column)
    for original_alias, normalized_alias in alias_map.items():
        # Only replace standalone alias usages followed by a dot
        sql = re.sub(rf'\b{original_alias}\.', f"{normalized_alias}.", sql)

    return sql

def get_ngrams(text, n) -> list:
    """Extract n-grams from the given text."""
    tokens = re.findall(r'\w+', text.lower())
    if len(tokens) < n:
        return []
    return zip(*[tokens[i:] for i in range(n)])

def evaluate_ngram_similarity(gen_sql, gold_sql, n=2) -> float:
    """Evaluate the n-gram Jaccard similarity between two SQL strings."""
    if not isinstance(gen_sql, str) or not isinstance(gold_sql, str):
        return 0.0

    # Basic tokenization and fallback if n is too large
    tokens_gen = re.findall(r'\w+', gen_sql.lower())
    tokens_gold = re.findall(r'\w+', gold_sql.lower())
    if not tokens_gen or not tokens_gold:
        return 0.0

    n = min(n, len(tokens_gen), len(tokens_gold))
    gen_ngrams = list(zip(*[tokens_gen[i:] for i in range(n)]))
    gold_ngrams = list(zip(*[tokens_gold[i:] for i in range(n)]))
    gen_ngram_counts = Counter(gen_ngrams)
    gold_ngram_counts = Counter(gold_ngrams)

    intersection_size = sum((gen_ngram_counts & gold_ngram_counts).values())
    union_size = sum((gen_ngram_counts | gold_ngram_counts).values())

    return intersection_size / union_size if union_size > 0 else 0.0

import re

def extract_names_from_schema(schema: str) -> set:
    # Extract table names after "# Table: "
    table_names = re.findall(r'# Table: (\w+)', schema)
    # Extract column names from inside the (name:type, ...) patterns
    column_names = re.findall(r'\((\w+):', schema)
    return set(table_names + column_names)


def extract_schema_terms(schema: str) -> set:
    """Extracts table and column names from a string-based schema."""
    if not isinstance(schema, str):
        return set()

    terms = set()

    # Extract table names from CREATE TABLE statements
    table_matches = re.findall(r'create\s+table\s+([a-zA-Z_][a-zA-Z0-9_]*)', schema, flags=re.IGNORECASE)
    terms.update(map(str.lower, table_matches))

    # Extract column names inside CREATE TABLE definitions
    column_blocks = re.findall(r'create\s+table\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\((.*?)\)', schema, flags=re.IGNORECASE | re.DOTALL)
    for block in column_blocks:
        column_defs = re.findall(r'\b([a-zA-Z_][a-zA-Z0-9_]*)\b\s+[a-zA-Z]', block)
        terms.update(map(str.lower, column_defs))

    return terms

def extract_reasoning(text: str) -> str:
    if not text:
        return ""
    
    # Split by </think> and take the last part
    parts = text.rsplit("</think>", 1)
    filtered_text = parts[0].strip() if len(parts) > 1 else text
    filtered_text = filtered_text.replace("<think>", "")

    # Remove any <sql>...</sql> content
    filtered_text = re.sub(r'<answer>.*?</answer>', '', filtered_text, flags=re.DOTALL)

    return filtered_text.strip()

# QUERY_TIMEOUT = 20  # seconds

# def _worker(db_path, sql, out_q):
#     try:
#         with sqlite3.connect(db_path) as conn:
#             cur = conn.cursor()
#             cur.execute(sql)
#             rows = cur.fetchall()
#         out_q.put(('success', rows))
#     except Exception:
#         out_q.put(('error', traceback.format_exc()))

# def execute_sql_with_timeout(db_path, sql, timeout=QUERY_TIMEOUT):
#     out_q = Queue()
#     p = Process(target=_worker, args=(db_path, sql, out_q))
#     p.start()

#     try:
#         status, payload = out_q.get(timeout=timeout)
#     except queue.Empty:
#         p.terminate()
#         raise TimeoutError(f"Query timed out after {timeout} s")

#     finally:
#         if p.is_alive():
#             p.terminate()
#         p.join()

#     if status == 'success':
#         return payload
#     else:
#         raise RuntimeError(payload)

import os
import re
import asyncio
import sqlite3
import threading
from typing import Tuple, Any, List, Set
from itertools import product
from collections import defaultdict
import random
from parse import get_all_preds_for_execution, remove_distinct
import time
import pickle as pkl
import subprocess
from itertools import chain
import pdb


# threadLock = threading.Lock()
TIMEOUT = 60
EXEC_TMP_DIR = 'tmp/'

def permute_tuple(element: Tuple, perm: Tuple) -> Tuple:
    assert len(element) == len(perm)
    return tuple([element[i] for i in perm])


def unorder_row(row: Tuple) -> Tuple:
    return tuple(sorted(row, key=lambda x: str(x) + str(type(x))))


# unorder each row in the table
# [result_1 and result_2 has the same bag of unordered row]
# is a necessary condition of
# [result_1 and result_2 are equivalent in denotation]
def quick_rej(result1: List[Tuple], result2: List[Tuple], order_matters: bool) -> bool:
    s1 = [unorder_row(row) for row in result1]
    s2 = [unorder_row(row) for row in result2]
    if order_matters:
        return s1 == s2
    else:
        return set(s1) == set(s2)


# return whether two bag of relations are equivalent
def multiset_eq(l1: List, l2: List) -> bool:
    if len(l1) != len(l2):
        return False
    d = defaultdict(int)
    for e in l1:
        d[e] = d[e] + 1
    for e in l2:
        d[e] = d[e] - 1
        if d[e] < 0:
            return False
    return True


def get_constraint_permutation(tab1_sets_by_columns: List[Set], result2: List[Tuple]):
    num_cols = len(result2[0])
    perm_constraints = [{i for i in range(num_cols)} for _ in range(num_cols)]
    if num_cols <= 3:
        return product(*perm_constraints)

    # we sample 20 rows and constrain the space of permutations
    for _ in range(20):
        random_tab2_row = random.choice(result2)

        for tab1_col in range(num_cols):
            for tab2_col in set(perm_constraints[tab1_col]):
                if random_tab2_row[tab2_col] not in tab1_sets_by_columns[tab1_col]:
                    perm_constraints[tab1_col].remove(tab2_col)
    return product(*perm_constraints)


# check whether two denotations are correct
def result_eq(result1: List[Tuple], result2: List[Tuple], order_matters: bool) -> bool:
    if len(result1) == 0 and len(result2) == 0:
        return True

    # if length is not the same, then they are definitely different bag of rows
    if len(result1) != len(result2):
        return False

    num_cols = len(result1[0])

    # if the results do not have the same number of columns, they are different
    if len(result2[0]) != num_cols:
        return False

    # unorder each row and compare whether the denotation is the same
    # this can already find most pair of denotations that are different
    if not quick_rej(result1, result2, order_matters):
        return False

    # the rest of the problem is in fact more complicated than one might think
    # we want to find a permutation of column order and a permutation of row order,
    # s.t. result_1 is the same as result_2
    # we return true if we can find such column & row permutations
    # and false if we cannot
    tab1_sets_by_columns = [{row[i] for row in result1} for i in range(num_cols)]

    # on a high level, we enumerate all possible column permutations that might make result_1 == result_2
    # we decrease the size of the column permutation space by the function get_constraint_permutation
    # if one of the permutation make result_1, result_2 equivalent, then they are equivalent
    for perm in get_constraint_permutation(tab1_sets_by_columns, result2):
        if len(perm) != len(set(perm)):
            continue
        if num_cols == 1:
            result2_perm = result2
        else:
            result2_perm = [permute_tuple(element, perm) for element in result2]
        if order_matters:
            if result1 == result2_perm:
                return True
        else:
            # in fact the first condition must hold if the second condition holds
            # but the first is way more efficient implementation-wise
            # and we use it to quickly reject impossible candidates
            if set(result1) == set(result2_perm) and multiset_eq(result1, result2_perm):
                return True
    return False


def replace_cur_year(query: str) -> str:
    return re.sub(
        "YEAR\s*\(\s*CURDATE\s*\(\s*\)\s*\)\s*", "2020", query, flags=re.IGNORECASE
    )

# ==================================== OG CODE ============================================
# get the database cursor for a sqlite database path
def get_cursor_from_path(sqlite_path: str):
    try:
        if not os.path.exists(sqlite_path):
            print("Openning a new connection %s" % sqlite_path)
        connection = sqlite3.connect(sqlite_path)
    except Exception as e:
        print(sqlite_path)
        raise e
    connection.text_factory = lambda b: b.decode(errors="ignore")
    cursor = connection.cursor()
    return cursor

async def exec_on_db_(sqlite_path: str, query: str) -> Tuple[str, Any]:
    query = replace_cur_year(query)
    cursor = get_cursor_from_path(sqlite_path)
    try:
        cursor.execute(query)
        result = cursor.fetchall()
        cursor.close()
        cursor.connection.close()
        return "result", result
    except Exception as e:
        cursor.close()
        cursor.connection.close()
        return "exception", e

async def exec_on_db(
    sqlite_path: str, query: str, process_id: str = "", timeout: int = TIMEOUT
) -> Tuple[str, Any]:
    try:
        return await asyncio.wait_for(exec_on_db_(sqlite_path, query), timeout)
    except asyncio.TimeoutError:
        return ('exception', TimeoutError)
    except Exception as e:
        return ("exception", e)

import apsw.bestpractice
import apsw

apsw.bestpractice.apply(apsw.bestpractice.recommended)

def execute_sql_with_timeout(db_path, sql):
    try:
        with apsw.Connection(db_path, flags=apsw.SQLITE_OPEN_READONLY) as connection:
            with apsw.ext.query_limit(
                connection,
                timeout=30,
                timeout_exception=TimeoutError,
            ):
                result = connection.execute(sql).fetchall()
                return ("result", result)
    except TimeoutError as timeout_error:
        return ('exception', timeout_error)
    except Exception as e:
        return ('exception', e)


# def exec_on_db(db_path: str, sql: str) -> tuple:
#     """
#     Synchronous version that returns result/exception tuples.
#     """
#     try:
#         result = execute_sql_with_timeout(db_path, sql)
#         return ("result", result)
#     except Exception as e:
#         return ("exception", e)

# postprocess the model predictions to avoid execution errors
# e.g. removing spaces between ">" and "="
def postprocess(query: str) -> str:
    query = query.replace('> =', '>=').replace('< =', '<=').replace('! =', '!=')
    return query


# approximate whether p_str and g_str are semantically equivalent
# db is the database path
# we are going to evaluate whether they are equivalent in all the databases
# that are in the same directory as db
# 0 if denotationally equivalent
# 1 otherwise
# the meaning of each auxillary argument can be seen in the parser definition in evaluation.py
def eval_exec_match(db: str, p_str: str, g_str: str, keep_distinct: bool, progress_bar_for_each_datapoint: bool, plug_value=False) -> int:
    # post-process the prediction.
    # e.g. removing spaces between ">" and "="
    p_str, g_str = postprocess(p_str), postprocess(g_str)
    if not keep_distinct:
        p_str = remove_distinct(p_str)
        g_str = remove_distinct(g_str)

    # we decide whether two denotations are equivalent based on "bag semantics"
    # https://courses.cs.washington.edu/courses/cse444/10sp/lectures/lecture16.pdf
    # if there is order by in query, then we assume order of the rows matter
    # order by might also be used to find the max/min instead of sorting,
    # but in that case the result mostly only contains one row and hence order_matters does not make a difference
    order_matters = 'order by' in g_str.lower()

    # find all databases in the same directory
    db_dir = os.path.dirname(db)
    db_paths = [os.path.join(db_dir, basename) for basename in os.listdir(db_dir) if '.sqlite' in basename]

    preds = [p_str]
    # if plug in value (i.e. we do not consider value prediction correctness)
    # enumerate all ways to plug in values in the gold query to the model predictions
    # otherwise, we only evaluate the predicted query with its own value prediction
    if plug_value:
        _, preds = get_all_preds_for_execution(g_str, p_str)
        # we did not add this line in our EMNLP work
        # this reduces "false negatives" when value is substituted
        preds = chain([p_str], preds)

    for pred in preds:

        pred_passes = 2
        # compare the gold and predicted denotations on each database in the directory
        # wrap with progress bar if required
        if progress_bar_for_each_datapoint:
            ranger = db_paths
        else:
            ranger = db_paths

        for db_path in ranger:
            # loop = asyncio.get_event_loop()
            # loop.run_until_complete(asyncio.wait(exec_on_db(db_path, g_str)))
            # loop.run_until_complete(asyncio.wait(exec_on_db(db_path, pred)))
            # g_flag, g_denotation = asyncio.run(exec_on_db(db_path, g_str))
            # p_flag, p_denotation = asyncio.run(exec_on_db(db_path, pred))
            g_flag, g_denotation = execute_sql_with_timeout(db_path, g_str)
            p_flag, p_denotation = execute_sql_with_timeout(db_path, pred)
            # print(f"[g_flag]: {g_flag}")
            # print(f"[p_flag]: {p_flag}")
            # print(f"[g_denotation]: {g_denotation}")
            # print(f"[p_denotation]: {p_denotation}")

            # we should expect the gold to be succesfully executed on the database

            if p_flag == 'exception':
                pred_passes = 0
                break
            elif g_flag == 'exception':
                pred_passes = 1
                break
            

        if pred_passes == 0:
            return 'Unexecutable', g_denotation, p_denotation
        if pred_passes == 1:
            return 'Gold Error', g_denotation, p_denotation
        # the model prediction has the same denotation as the gold for all databases

    # none of the predictions passed
    return 'Executed', g_denotation, p_denotation
