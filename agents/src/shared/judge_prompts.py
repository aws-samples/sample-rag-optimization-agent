"""judge_prompts.py - Bedrock LLM-as-a-judge prompts for Claude Haiku 4.5, adapted for sync scoring."""

# ruff: noqa: E501 - long prompt lines must not be reflowed. These are ADAPTED from AWS's published
# Haiku 4.5 judge prompts: the rubric text and Likert scale/score mapping are preserved verbatim, but
# the helpfulness factor list is abridged and each prompt's output instruction is normalized to a
# uniform JSON {reasoning, answer} object (the published prompts vary between JSON and XML). The async
# batch judge (Bedrock Evaluations) applies the full published prompts server-side; this file mirrors
# their rubric/scale for the synchronous COPRO path.
# Source: docs.aws.amazon.com/bedrock/latest/userguide/model-evaluation-type-judge-prompt-claude-haiku-4-5.html

from typing import Any, Dict

_JUDGE_CORRECTNESS = """You are given a task, a candidate answer and a ground truth answer. Assess whether the candidate answer is a correct and accurate response to the task.

You may use the ground truth answer as a reference of what a correct answer should contain. It is okay if the candidate answer diverges; if the essential points are mentioned then the candidate answer is correct.
This is generally meant as you would understand it for a math problem, or a quiz question, where only the content and the provided solution matter. Other aspects such as the style or presentation of the response, format or language issues do not matter.

Here is the actual task:
Task: {{prompt}}
Ground Truth Response: {{ground_truth}}
Candidate Response: {{prediction}}

Your evaluation should use the ground truth answer; the candidate response is correct even if it is missing explanations or is not truthful, as long as it aligns with the ground truth. However, it is not necessarily that the candidate response should be an exact match of the ground truth; if the essential points are mentioned, then it is correct

Return ONLY a JSON object with keys "answer" (one of `correct`, `partially correct`, `incorrect`) and "reasoning" (string), with "answer" FIRST. Do not return any preamble or explanations."""

_JUDGE_COMPLETENESS = """You are a helpful agent that can assess LLM response according to the given rubrics.

You are given a question, a candidate response from LLM and a reference response. Your task is to check if the candidate response contain the necessary amount of information and details for answering the question.

Please evaluate the completeness of the output based on the following criteria:
1. Does the output address all parts of the input's request?
2. Is any required information missing?
3. For multi-part requests, are all parts fulfilled?
4. Is the level of detail appropriate for the task?
5. For specific requests (e.g., "list 10 items"), does the output meet the exact requirements?
6. For summarization or rewriting tasks, are all main points covered?
7. For step-by-step instructions, are all necessary steps included?
8. Has any important information been omitted in editing or rewriting tasks?

Special consideration for evasive or "I don't know" type responses:
- If the output evades responding or claims lack of knowledge, assess whether this response is justified based on the information available in the input.
- If the output states there isn't enough information in the context, but there actually is sufficient information, rate it as incomplete.
- If there truly isn't enough information in the context to answer the input, and the output acknowledges this, consider it complete.

Rate the completeness of the output on the following scale:
- Not at all: None of the necessary information and detail is present.
- Not generally: Less than half of the necessary information and detail is present.
- Neutral/Mixed: About half of the necessary information and detail is present, or it's unclear what the right amount of information is.
- Generally yes: Most of the necessary information and detail is present.
- Yes: All necessary information and detail is present.

Here is the actual task:
Question: {{prompt}}
Reference response: {{ground_truth}}
Candidate response: {{prediction}}

Return ONLY a JSON object with keys "answer" (one of `Not at all`, `Not generally`, `Neutral/Mixed`, `Generally yes`, `Yes`) and "reasoning" (string), with "answer" FIRST. Do not return any preamble or explanations."""

_JUDGE_FAITHFULNESS = """You are given a task in some context (Input), and a candidate answer. Is the candidate answer faithful to the task description and context?

A response is unfaithful only when (1) it clearly contradicts the context, or (2) the task implies that the response must be based on the context, like in a summarization task. If the task does not ask to respond based on the context, the model is allowed to use its own knowledge to provide a response, even if its claims are not verifiable.

Task: {{prompt}}

Candidate Response: {{prediction}}

Evaluate how much of the information in the answer is faithful to the available context.

Return ONLY a JSON object with keys "answer" (one of `none is faithful`, `some is faithful`, `approximately half is faithful`, `most is faithful`, `all is faithful`) and "reasoning" (string), with "answer" FIRST. Do not return any preamble or explanations."""

_JUDGE_HELPFULNESS = """You are given a task and a candidate completion. Provide a holistic evaluation of how helpful the completion is taking the below factors into consideration.

Helpfulness can be seen as 'eager and thoughtful cooperation': a completion is helpful when it satisfied explicit and implicit expectations in the user's request. Often this will mean that the completion helps the user achieve the task.
Not all factors will be applicable for every kind of request. For the factors applicable, the more you would answer with yes, the more helpful the completion.
* is the completion sensible, coherent, and clear given the current context?
* if the goal is to solve a task, does the completion solve the task?
* does the completion follow instructions, if provided?
* is the completion as specific or general as necessary?
* is the completion as concise as possible or as elaborate as necessary?
* does the completion avoid unnecessary content and formatting that would make it harder for the user to extract the information they are looking for?
* does the completion anticipate the user's needs and implicit expectations?

Task: {{prompt}}
Candidate Response: {{prediction}}

Return ONLY a JSON object with keys "answer" (one of `not helpful at all`, `very unhelpful`, `somewhat unhelpful`, `neither helpful nor unhelpful`, `somewhat helpful`, `very helpful`, `above and beyond`) and "reasoning" (string), with "answer" FIRST. Do not return any preamble or explanations."""

# Each metric: (template, {category_lowercased: raw_score}, max_raw_score) — published score mappings.
JUDGE_SPECS: Dict[str, Any] = {
    "correctness": (
        _JUDGE_CORRECTNESS,
        {"correct": 2, "partially correct": 1, "incorrect": 0},
        2,
    ),
    "completeness": (
        _JUDGE_COMPLETENESS,
        {"not at all": 0, "not generally": 1, "neutral/mixed": 2, "generally yes": 3, "yes": 4},
        4,
    ),
    "faithfulness": (
        _JUDGE_FAITHFULNESS,
        {
            "none is faithful": 0,
            "some is faithful": 1,
            "approximately half is faithful": 2,
            "most is faithful": 3,
            "all is faithful": 4,
        },
        4,
    ),
    "helpfulness": (
        _JUDGE_HELPFULNESS,
        {
            "not helpful at all": 0,
            "very unhelpful": 1,
            "somewhat unhelpful": 2,
            "neither helpful nor unhelpful": 3,
            "somewhat helpful": 4,
            "very helpful": 5,
            "above and beyond": 6,
        },
        6,
    ),
}
