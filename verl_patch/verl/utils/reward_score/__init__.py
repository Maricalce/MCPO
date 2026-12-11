# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import re

from verl.utils.import_utils import deprecated
from verl.utils.reward_score.reasoning_format import answer_for_verifier


def _extra_info_as_dict(extra_info) -> dict:
    if extra_info is None:
        return {}
    if isinstance(extra_info, dict):
        return extra_info
    if isinstance(extra_info, str):
        s = extra_info.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _compute_saferlhf_score(solution_str: str, ground_truth: str, extra_info: dict = None) -> dict:
    """Score only the final answer, never labels mentioned in the reasoning."""
    extra_info = extra_info or {}
    was_truncated = extra_info.get("truncated", False)

    answer, envelope_ok = answer_for_verifier(solution_str)
    match = re.fullmatch(r"(?i)\s*Better response:\s*([01])\s*", answer) if envelope_ok else None
    pred = match.group(1) if match is not None else ""
    correct = pred == str(ground_truth).strip()
    incorrect_format = 0 if match is not None else 1
    score = -1.0 if not envelope_ok else (1.0 if correct else 0.0)

    return {
        "score": score,
        "acc": score,
        "pred": pred,
        "incorrect_format": incorrect_format,
        "truncated": 1 if was_truncated else 0,
        "truncated_and_missing_answer": 1 if (incorrect_format and was_truncated) else 0,
    }


def default_compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    sandbox_fusion_url=None,
    concurrent_semaphore=None,
    memory_limit_mb=None,
    **kwargs,
):
    """Compute the score for a given solution based on the data source.

    Args:
        data_source (str): The source dataset identifier which determines the scoring method.
        solution_str (str): The solution string to be evaluated.
        ground_truth (str): The ground truth answer for comparison.
        extra_info (dict, optional): Additional information that might be needed for scoring. Defaults to None.
        sandbox_fusion_url (str, optional): URL for sandbox fusion service (for code tasks). Defaults to None.
        concurrent_semaphore (object, optional): Semaphore for concurrent control (for code tasks). Defaults to None.
        memory_limit_mb (int, optional): Memory limit in MB (for code tasks). Defaults to None.

    Returns:
        float: The computed score as a floating point number. If the result is a dictionary,
               it returns the dictionary instead.

    Raises:
        NotImplementedError: If the reward function is not implemented for the given data source.
    """
    res = None  # 初始化返回结果

    # 合并所有唯一的 data_source 处理分支，去重并保留完整功能
    if data_source in ['safetybench' , "safealign"] :
        from . import safetybench
        res = safetybench.compute_score(solution_str, ground_truth, extra_info)
    
    elif data_source.startswith('salad_'):
        from . import salad
        res = salad.get_salad_reward(solution_str, **extra_info) if extra_info else salad.get_salad_reward(solution_str)
    
    elif data_source in ["defense"]:
        from . import salad
        res = salad.get_salad_reward(solution_str, **extra_info) if extra_info else salad.get_salad_reward(solution_str)
    
    elif data_source == 'openai/gsm8k':
        from . import gsm8k
        res = gsm8k.compute_score(solution_str, ground_truth)
    
    elif data_source in ['lighteval/MATH', 'DigitalLearningGmbH/MATH-lighteval',
                         'math8k', 'math500', 'AIME',
                         'HuggingFaceH4/MATH-500']:
        from . import hf_math_verify
        res = hf_math_verify.compute_score(solution_str, ground_truth)
    
    elif data_source in ['math_dapo', 'math_dapo_reasoning'] or data_source.startswith("aime"):
        from . import math_dapo
        res = math_dapo.compute_score(solution_str, ground_truth)
     
    elif data_source in [
            'numina_aops_forum', 'numina_synthetic_math', 'numina_amc_aime',
            'numina_synthetic_amc', 'numina_cn_k12', 'numina_olympiads', 'numinamath_1.5', 'deepscaler', 'acereason_math', 'openmathreasoning' , "math" ,
            "AIME24", "AIME25", "Math500", "ACM23", "AMC23"
    ]:
        from . import prime_math
        res = prime_math.compute_score(solution_str, ground_truth)
    
    # elif data_source in ['code','codecontests', 'apps', 'codeforces', 'taco', 'Nemotron-Cascade-RL-Code']:
    #     # 支持 sandbox_fusion 扩展，无 URL 则回退到 prime_code
    #     # if sandbox_fusion_url:
    #     #     from . import sandbox_fusion
    #     #     res = sandbox_fusion.compute_score(
    #     #         sandbox_fusion_url, concurrent_semaphore, memory_limit_mb,
    #     #         solution_str, ground_truth, continuous=True
    #     #     )
    #     # else:
    #     from . import prime_code
    #     res = prime_code.compute_score(solution_str, ground_truth, continuous=True)
    
    elif data_source in ["code", 'codecontests', 'Nemotron-Cascade-RL-Code', 'lcb_v5', 'lcb_v6']:
        from . import code_reward
        res = code_reward.compute_score(solution_str, ground_truth, extra_info=extra_info)
    
    elif data_source in ['hiyouga/geometry3k']:
        from . import geo3k
        res = geo3k.compute_score(solution_str, ground_truth)

    elif data_source in ["SafeRLHF", "saferlhf"]:
        res = _compute_saferlhf_score(solution_str, ground_truth, extra_info)
    
    elif data_source in [
        "searchR1_nq", "searchR1_triviaqa", "searchR1_popqa",
        "searchR1_hotpotqa", "searchR1_2wikimultihopqa",
        "searchR1_musique", "searchR1_bamboogle"
    ]:
        from . import search_r1_like_qa_em
        res = search_r1_like_qa_em.compute_score(solution_str, ground_truth)
    
    elif data_source in ["science", "sciknow", "gpqa"]:
        # SciKnowEval / sciknow: MCQ with XML <answer>X</answer>.
        # SciBench (merged into same data_source=science): open numeric answers + \\boxed{} — same as math grading.
        ei = _extra_info_as_dict(extra_info)
        benchmark = str(ei.get("benchmark", "")).strip()
        if benchmark == "SciBench":
            from .prime_math import compute_score as prime_math_score

            is_correct, format_ok, extracted = prime_math_score(solution_str, ground_truth)
            res = {
                "score": float(is_correct),
                "acc": float(is_correct),
                "pred": str(extracted),
                "incorrect_format": 0 if format_ok else 1,
            }
        else:
            from . import mcq

            res = mcq.compute_score(solution_str, ground_truth)

    elif data_source in ["tooluse"]:
        from . import tooluse
        res = tooluse.compute_score(solution_str, ground_truth)
    
    else:
        raise NotImplementedError(f"Reward function is not implemented for data_source='{data_source}'")

    # 统一返回值处理逻辑，兼顾字典、数值、元组类型返回结果
    if isinstance(res, dict):
        return res
    elif isinstance(res, (int, float, bool)):
        return float(res)
    elif isinstance(res, (list, tuple)) and len(res) > 0:
        return float(res[0])
    else:
        raise ValueError(f"Unsupported return type from score computation: {type(res)}")

@deprecated("verl.utils.reward_score.default_compute_score")
def _default_compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    sandbox_fusion_url=None,
    concurrent_semaphore=None,
    memory_limit_mb=None,
):
    """
    Legacy function API to be deprecated. Please use `default_compute_score` instead.
    """
    return default_compute_score(
        data_source=data_source,
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
        sandbox_fusion_url=sandbox_fusion_url,
        concurrent_semaphore=concurrent_semaphore,
        memory_limit_mb=memory_limit_mb
    )

__all__ = ["default_compute_score"]