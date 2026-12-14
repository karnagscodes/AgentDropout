#!/usr/bin/env python
# -*- coding: utf-8 -*-

import ast
import re
import astunparse
from typing import List

from AgentDropout.tools.coding.executor_utils import function_with_timeout
from AgentDropout.tools.coding.executor_types import ExecuteResult, Executor
import timeout_decorator

def get_call_str(assert_statement: str) -> str:
    ast_parsed = ast.parse(assert_statement)
    try:
        call_str = ast_parsed.body[0].test.left # type: ignore
    except:
        call_str = ast_parsed.body[0].test # type: ignore

    return astunparse.unparse(call_str).strip()

def get_output(func: str, assert_statement: str, timeout: int = 5) -> str:
    try:
        ns = {}
        exec(f"from typing import *\n{func}", ns)
        func_call = get_call_str(assert_statement)
        output = function_with_timeout(eval, (func_call, ns), timeout)
        return output
    except TimeoutError:
        return "TIMEOUT"
    except Exception as e:
        return str(e)

# B2 (13 Dec 2026), used only when FIX_CODE_FENCE=1. The released agents remove the code fence with
# str.lstrip("```python\n"), which strips a *set of characters*, not a prefix: a reply that opens
# with prose keeps the prose and fails to run (Llama-3-8B: 45 of 100 questions). This takes the
# first ```python (or ```py) block, else the first bare ``` block that starts a line, else the
# whole reply with a stray leading/trailing fence removed. Checked offline on every logged
# Programming Expert reply: no reply that ran under the released code fails under this one.
_LANG_BLOCK = re.compile(r"```[ \t]*(?:python3?|py)[ \t]*\r?\n(.*?)(?:```|\Z)", re.S | re.I)
_BARE_BLOCK = re.compile(r"(?:\A|\n)```[ \t]*\r?\n(.*?)(?:\n```|\Z)", re.S)

def extract_code_block(response: str) -> str:
    m = _LANG_BLOCK.search(response) or _BARE_BLOCK.search(response)
    if m:
        return m.group(1).strip("\n")
    code = response.strip()
    code = re.sub(r"\A```[A-Za-z0-9]*[ \t]*\r?\n?", "", code)
    code = re.sub(r"\r?\n?```[ \t]*\Z", "", code)
    return code

@timeout_decorator.timeout(5, timeout_exception=StopIteration)
def execute_code_get_return(code: str):
    local_vars = {}
    try:
        exec(code, {}, local_vars)
        if 'answer' in local_vars:
            return local_vars['answer']
        else:
            return None
    except StopIteration:
        return None  # 超时时返回 None
    except Exception as e:
        return f"Error occurred: {e}"

class PyExecutor(Executor):
    def execute(self, func: str, tests: List[str], timeout: int = 5, verbose: bool = True) -> ExecuteResult:
        # Combine function code and assert statement
        imports = 'from typing import *'
        func_test_list = [f'{imports}\n{func}\n{test}' for test in tests]

        # Run the tests and collect the results
        success_tests = []
        failed_tests = []
        is_passing = True
        num_tests = len(func_test_list)
        for i in range(num_tests):
            try:
                function_with_timeout(exec, (func_test_list[i], {}), timeout)
                success_tests.append(tests[i])
            except Exception:
                output = get_output(func, tests[i], timeout=timeout)
                failed_tests.append(f"{tests[i]} # output: {output}")
                is_passing = False

        state = [test in success_tests for test in tests]

        feedback = "Tests passed:\n" + "\n".join(success_tests) + "\n\nTests failed:"
        feedback += "\n" + "\n".join(failed_tests)
        return is_passing, feedback, tuple(state)

    def evaluate(self, name: str, func: str, test: str, timeout: int = 5) -> bool:
        """
        Evaluates the implementation on Human-Eval Python.

        probably should be written in a dataset-agnostic way but not now
        """
        
        code = f"""{func}

{test}

check({name})
    """
        try:
            function_with_timeout(exec, (code, {}), timeout)
            return True
        except Exception:
            return False
        