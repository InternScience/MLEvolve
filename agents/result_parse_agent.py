import logging
import math
import re
import time
from typing import cast

from llm import FunctionSpec, compile_prompt_to_md, query
from engine.search_node import SearchNode
from engine.executor import ExecutionResult
from utils.metric import MetricValue, WorstMetricValue
from utils.response import wrap_code
from engine.validation import call_validate, _validate_submission_with_retry, validate_submission_content_quality
from agents import data_leakage_agent
from agents.triggers import should_check_data_leakage

logger = logging.getLogger("MLEvolve")

metric_direction_func_spec = FunctionSpec(
    name="determine_metric_direction",
    json_schema={
        "type": "object",
        "properties": {
            "lower_is_better": {
                "type": "boolean",
                "description": "true if the metric should be minimized (i.e. a lower metric value is better, such as with MSE, RMSE, MAE, loss, error rate), false if the metric should be maximized (i.e. a higher metric value is better, such as with accuracy, F1 score, AUC, precision, recall, Jaccard score, IoU).",
            },
            "reasoning": {
                "type": "string",
                "description": "Brief explanation of why this metric direction is chosen based on the task's evaluation metric description.",
            },
        },
        "required": ["reasoning"],
    },
    description="Determine whether the evaluation metric should be minimized or maximized based on the task description.",
)


def determine_metric_direction(agent, task_desc=None) -> None:
    logger.info("=" * 80)
    logger.info("Starting pre-determination of metric optimization direction...")
    logger.info("=" * 80)

    description = compile_prompt_to_md(agent.task_desc if task_desc is None else task_desc)
    prompt = f"""You are analyzing a machine learning competition task. Your task is to determine whether the evaluation metric should be minimized or maximized.

    **IMPORTANT: Focus on the EVALUATION section in the task description, which specifies the metric used to score submissions.**

    Task Description:
    {description}

    Based on the evaluation metric mentioned in the task description, determine:
    - If the metric should be MINIMIZED (lower is better), set lower_is_better to TRUE.
    Examples: MSE, RMSE, MAE, Cross-Entropy Loss, Log Loss, Error Rate
    - If the metric should be MAXIMIZED (higher is better), set lower_is_better to FALSE.
    Examples: Accuracy, F1 Score, AUC-ROC, Precision, Recall, Jaccard Score, IoU, mAP

    **Pay special attention to:**
    1. The "Evaluation" or "Metric" section in the task description
    2. Common metric conventions (e.g., accuracy is always maximized, MSE is always minimized)
    3. Whether the metric measures error/loss (minimize) or performance/quality (maximize)

    Provide clear reasoning based on the evaluation metric specified in the task.
    If the direction cannot be determined from the task, omit lower_is_better.
    """

    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            if attempt == 1:
                logger.info(f"Attempt {attempt}/{max_retries} to determine metric direction...")
            else:
                logger.info(f"Retry attempt {attempt}/{max_retries} to determine metric direction...")
            response = cast(
                dict,
                query(
                    system_message=prompt,
                    user_message=None,
                    func_spec=metric_direction_func_spec,
                    model=agent.acfg.feedback.model,
                    stage="feedback",
                    temperature=agent.acfg.feedback.temp,
                    cfg=agent.cfg
                ),
            )

            lower_is_better = response.get("lower_is_better")
            if lower_is_better is None:
                logger.warning("Task description did not establish metric direction")
                return
            if type(lower_is_better) is not bool:
                raise ValueError("Metric direction must be a JSON boolean")
            agent.metric_maximize = not lower_is_better
            reasoning = response.get("reasoning", "")
            agent.metric_maximize_reasoning = reasoning

            logger.info("=" * 80)
            logger.info("Pre-determination completed successfully:")
            logger.info(f"  - lower_is_better = {lower_is_better}")
            logger.info(f"  - maximize = {agent.metric_maximize}")
            logger.info(f"  - Reasoning: {reasoning}")
            logger.info("=" * 80)
            logger.info(f"All subsequent nodes MUST use maximize={agent.metric_maximize}, otherwise they will be marked as buggy")
            logger.info("=" * 80)
            return

        except Exception as e:
            logger.warning(f"Attempt {attempt}/{max_retries} failed: {e}")
            if attempt < max_retries:
                logger.info("Retrying in a moment...")
                time.sleep(1)
            else:
                logger.error("=" * 80)
                logger.error(f"All {max_retries} attempts failed. Last error: {e}")
                logger.warning("Metric direction remains unset until a validated execution review provides it")


def get_review_func_spec(use_memory: bool) -> FunctionSpec:
    properties = {
        "is_bug": {
            "type": "boolean",
            "description": "true if the output log shows that the execution failed or has some bug, otherwise false. "
                           "Focus only on actual execution errors, exceptions, or crashes.",
        },
        "summary": {
            "type": "string",
            "description": "Provide a concise summary (2-3 sentences) of the execution outcome. "
                           "If successful, describe the key empirical results. "
                           "If failed, describe the error encountered. "
                           "Focus on observations only — do not include suggestions for improvement.",
        },
        "metric": {
            "type": "number",
            "description": "If the code ran successfully, report the value of the validation metric. Otherwise, leave it null.",
        },
        "lower_is_better": {
            "type": "boolean",
            "description": "true if the metric should be minimized (i.e. a lower metric value is better, such as with MSE), false if the metric should be maximized (i.e. a higher metric value is better, such as with accuracy).",
        },
    }
    required = ["is_bug", "summary", "metric", "lower_is_better"]
    if use_memory:
        properties["code_summary"] = {
            "type": "string",
            "description": "Write a summary including the methods used in each stage of the code, such as data preprocessing, feature engineering, model architecture, etc.",
        }
        required.append("code_summary")
    return FunctionSpec(
        name="submit_review",
        json_schema={"type": "object", "properties": properties, "required": required},
        description="Submit a review evaluating the output of the training script.",
    )


def _build_introduction(agent) -> str:
    use_memory = getattr(agent.acfg, "use_global_memory", False)
    intro = (
        "You are a Kaggle grandmaster attending a competition. "
        "You have written code to solve this task and now need to evaluate the output of the code execution. "
        "You should determine if there were any bugs as well as report the empirical findings.\n\n"
        "You MUST respond with a JSON object containing ALL of the following fields:\n"
        "- \"is_bug\": (boolean) true if execution failed or has bugs, false otherwise. Must be a JSON boolean (true/false), NOT a string.\n"
        "- \"summary\": (string) A concise 2-3 sentence summary of the execution outcome.\n"
        "- \"metric\": (number or null) The validation metric value as a raw JSON number (e.g. 0.9995), NOT a string. If failed, use null.\n"
        "- \"lower_is_better\": (boolean) true if the metric should be minimized, false if maximized. Must be a JSON boolean (true/false), NOT a string.\n"
    )
    if use_memory:
        intro += (
            "- \"code_summary\": (string) A concise method summary of the code, covering key parts such as "
            "data preprocessing, feature engineering, model architecture/training, and validation strategy.\n"
        )
    intro += "\nDo NOT omit any field."
    return intro + "\n\nTask description:\n" + agent.task_desc
    


def _check_submission_file(agent, node: SearchNode) -> bool:
    correct_path = agent.cfg.workspace_dir / "submission" / f"submission_{node.id}.csv"

    if not correct_path.exists():
        wrong_path = agent.cfg.workspace_dir / f"submission_{node.id}.csv"
        if wrong_path.exists():
            correct_path.parent.mkdir(parents=True, exist_ok=True)
            wrong_path.rename(correct_path)
            logger.warning(f" {wrong_path} are moved to {correct_path}")

    return correct_path.exists()


def _save_code_summary(agent, node: SearchNode, response: dict):
    use_memory = getattr(agent.acfg, "use_global_memory", False)
    if not use_memory:
        node.code_summary = None
        return
    if "code_summary" in response and response["code_summary"]:
        node.code_summary = response["code_summary"]
        logger.info(f"Saved code summary for node {node.id}")
    else:
        logger.warning(f"Node {node.id} missing code_summary in response")
        node.code_summary = None


def _determine_buggy(node: SearchNode, response: dict, has_csv_submission: bool):
    failure_reasons = []
    if response["is_bug"]:
        failure_reasons.append("execution error detected")
    if node.exc_type is not None:
        failure_reasons.append(f"exception raised: {node.exc_type}")
    if response["metric"] is None:
        failure_reasons.append("no metric value reported")
    if not has_csv_submission:
        failure_reasons.append("submission file not found")

    node.is_buggy = len(failure_reasons) > 0
    if node.is_buggy:
        logger.warning(f"Node {node.id} marked as buggy: {'; '.join(failure_reasons)}")


def _validate_format_with_retry(agent, node: SearchNode):
    exp_id = agent.cfg.exp_name.split("_")[2]
    submission_path = agent.cfg.workspace_dir / "submission" / f"submission_{node.id}.csv"

    status, res = _validate_submission_with_retry(
        exp_id=exp_id,
        submission_path=submission_path,
        cfg=agent.cfg,
        max_attempts=2,
        sample_path=None,
    )

    if status:
        if not res['is_valid']:
            logger.warning(f"[validate] node {node.id}: invalid after retry attempts.")
            node.is_valid = False
            node.is_buggy = True
            node._term_out.append(f"\n{res['result']}")
            node.analysis = f"FORMAT_ERROR: Execution succeeded but submission file failed format validation.\n\nDetails:\n{res['result']}"
        else:
            _check_content_quality(agent, node, submission_path)
    else:
        logger.error(f"An unexpected error occurred: {res}, skip this stage.")
        logger.info(f"Node {node.id} format validation passed. Now checking content quality...")
        content_valid, content_error = validate_submission_content_quality(
                submission_path=submission_path,
                sample_path=None,
                constant_threshold=0.95,
            )

        if not content_valid:
            _mark_content_quality_failure(node, content_error)
        else:
            logger.info(f"[validate] node {node.id}: valid")
            node.is_valid = True


def _validate_format_simple(agent, node: SearchNode):
    exp_id = agent.cfg.exp_name.split("_")[2]
    submission_path = agent.cfg.workspace_dir / "submission" / f"submission_{node.id}.csv"

    status, res = call_validate(exp_id=exp_id, submission_path=submission_path)
    if status:
        if not res['is_valid']:
            logger.warning(f"[validate] node {node.id}: invalid.")
            node.is_valid = False
            node.is_buggy = True
            node._term_out.append(f"\n{res['result']}")
            node.analysis = f"FORMAT_ERROR: Execution succeeded but submission file failed format validation.\n\nDetails:\n{res['result']}"
        else:
            _check_content_quality(agent, node, submission_path)
    else:
        logger.error(f"An unexpected error occurred: {res}, skip this stage.")


def _check_content_quality(agent, node: SearchNode, submission_path):
    logger.info(f"Node {node.id} format validation passed. Now checking content quality...")
    content_valid, content_error = validate_submission_content_quality(
            submission_path=submission_path,
            sample_path=None,
            constant_threshold=0.95,
        )

    if not content_valid:
        _mark_content_quality_failure(node, content_error)
    else:
        logger.info(f"✅ Node {node.id} passed both format and content quality checks.")
        node.is_valid = True


def _mark_content_quality_failure(node: SearchNode, content_error):
    logger.warning(f"Node {node.id} is marked as buggy due to content quality check failure.")
    node.is_valid = False
    node.is_buggy = True
    error_message = (
        "Submission format is correct, but content quality check FAILED:\n\n"
        f"{content_error}\n\n"
        "🚨 CRITICAL: All predictions must come from actual model inference.\n"
        "You must:\n"
        "1. Load each test sample\n"
        "2. Preprocess it with the same transformations as training\n"
        "3. Run model.predict() / model.forward() on the sample\n"
        "4. Use the model's output as the prediction\n\n"
        "Filling submissions with constants, placeholders, or dummy values is STRICTLY FORBIDDEN."
    )
    node._term_out.append(f"\n{error_message}")
    node.analysis = f"CONTENT_QUALITY_ERROR: This previous solution runs without bugs and has correct format, but failed content quality check.\n\nDetails:\n{content_error}"


def _validate_metric_direction(agent, node: SearchNode, response: dict):
    lower_is_better = response.get("lower_is_better")
    with agent.journal_lock:
        if agent.metric_maximize is None and type(lower_is_better) is bool:
            agent.metric_maximize = not lower_is_better
            agent.metric_maximize_reasoning = "First validated execution review"
            logger.info("Metric direction established by execution review: maximize=%s", agent.metric_maximize)
        maximize = agent.metric_maximize

    if maximize is None:
        node.is_buggy = True
        node.metric = WorstMetricValue()
        node.analysis += "\nMetric direction could not be determined."
        return

    returned_maximize = not lower_is_better if type(lower_is_better) is bool else maximize
    if returned_maximize != maximize:
        logger.error("=" * 80)
        logger.error(f"METRIC DIRECTION MISMATCH for Node {node.id}!")
        logger.error(f"  - Returned lower_is_better = {response['lower_is_better']} (maximize={returned_maximize})")
        logger.error(f"  - Pre-determined maximize = {agent.metric_maximize}")
        logger.error(f"  - Marking this node as BUGGY, will NOT update top candidates")
        logger.error("=" * 80)
        node.is_buggy = True
        node.metric = WorstMetricValue()
        node.analysis = (
            f"{node.analysis}\n\n[ERROR] Metric direction mismatch detected:\n"
            f"- Returned lower_is_better={response['lower_is_better']} (maximize={returned_maximize})\n"
            f"- Expected maximize={agent.metric_maximize}\n"
            f"- Pre-determination reasoning: {agent.metric_maximize_reasoning or 'N/A'}\n"
            f"This node is marked as buggy and will not be considered for best/top candidates."
        )
    else:
        logger.info(f"Node {node.id} metric direction validated: maximize={agent.metric_maximize}")
        node.metric = MetricValue(
            response["metric"], maximize=maximize
        )


def _check_data_leakage(agent, node: SearchNode, response: dict):
    if not (agent.acfg.check_data_leakage and should_check_data_leakage(agent, node)):
        return

    logger.warning(
        f"Node {node.id} triggers data leakage check due to extreme metric value: {node.metric.value}"
    )

    leakage_result = data_leakage_agent.run(agent, node)

    if leakage_result["has_leakage"] and leakage_result["confidence"] in ["high", "medium"]:
        logger.error(
            f"⚠️  Node {node.id} detected data leakage with {leakage_result['confidence']} confidence. "
            f"Marking as buggy and resetting metric."
        )
        node.is_buggy = True
        node.metric = WorstMetricValue()
        node.analysis = (
            f"⚠️ DATA LEAKAGE DETECTED (Confidence: {leakage_result['confidence'].upper()})\n\n"
            f"{leakage_result['reason']}\n\n"
            f"The validation metric was {response['metric']:.4f} which is unrealistically extreme due to data leakage. "
            f"To fix this issue, you need to:\n"
            f"1. Carefully review the train/validation split logic\n"
            f"2. Ensure no validation/test data is used during training\n"
            f"3. Check that feature engineering only uses training data statistics\n"
            f"4. Verify data augmentation doesn't leak validation samples\n"
            f"5. Ensure proper temporal/group separation if applicable"
        )
        logger.info(f"Updated node.analysis with leakage detection details for debugging")
    else:
        if leakage_result["has_leakage"]:
            logger.info(
                f"Node {node.id} has potential leakage but confidence is low. Not marking as buggy."
            )
        else:
            logger.info(
                f"Node {node.id} extreme value is justified: {leakage_result['reason']}"
            )


def _save_to_global_memory(agent, node: SearchNode):
    if agent.global_memory and not node.is_buggy and node.metric and node.metric.value is not None:
        try:
            parent_node = node.parent
            agent.global_memory.save_node(node, parent_node)
        except Exception as e:
            logger.warning(f"[AgentSearch] Failed to save node {node.id} to global memory: {e}")


_FINAL_SCORE = re.compile(
    r"^\s*Final Validation Score\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$",
    flags=re.IGNORECASE,
)


def _review_bool(value) -> bool | None:
    if type(value) is bool:
        return value
    if isinstance(value, str):
        value = value.strip().lower()
        if value in ("true", "1", "yes"):
            return True
        if value in ("false", "0", "no"):
            return False
    return None


def _finite_metric(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _reported_final_score(output: list[str]) -> float | None:
    for line in reversed("".join(output).splitlines()):
        match = _FINAL_SCORE.fullmatch(line)
        if match:
            return _finite_metric(match[1])
    return None


def run(agent, node: SearchNode, exec_result: ExecutionResult) -> SearchNode:
    node.absorb_exec_result(exec_result)
    has_csv_submission = _check_submission_file(agent, node)
    final_score = _reported_final_score(exec_result.term_out)
    can_fallback = (
        node.exc_type is None and has_csv_submission and final_score is not None
        and agent.metric_maximize is not None
    )
    prompt = {
        "Introduction": _build_introduction(agent),
        "Implementation": wrap_code(node.code),
        "Execution output": wrap_code(node.term_out, lang=""),
    }

    response = None
    for _ in range(3):
        try:
            logger.info("Agent is parsing execution results for node %s", node.id)
            review = query(
                system_message=prompt,
                user_message=None,
                func_spec=get_review_func_spec(getattr(agent.acfg, "use_global_memory", False)),
                model=agent.acfg.feedback.model,
                stage="feedback",
                temperature=agent.acfg.feedback.temp,
                cfg=agent.cfg,
            )
            if not isinstance(review, dict) or _review_bool(review.get("is_bug")) is None:
                raise ValueError("Execution review is missing a boolean is_bug")
            response = {
                **review,
                "is_bug": _review_bool(review["is_bug"]),
                "lower_is_better": _review_bool(review.get("lower_is_better")),
            }
            break
        except Exception as exc:
            logger.warning("[parse] review unavailable for node %s: %s", node.id, exc)
            if can_fallback:
                break

    if response is None:
        if not can_fallback:
            logger.error("Execution result parsing failed for node %s", node.id)
            node.is_buggy = True
            node.metric = WorstMetricValue()
            node.analysis = "Execution result parsing failed after multiple attempts."
            return node
        logger.info("[parse] node %s: using printed score and submission checks after review failure", node.id)
        response = {
            "is_bug": False,
            "summary": "Execution review unavailable. Using the script's final validation score.",
        }

    reviewed_metric = _finite_metric(response.get("metric"))
    response["metric"] = final_score if final_score is not None else reviewed_metric
    node.analysis = response.get("summary") or "No summary returned by model."
    _save_code_summary(agent, node, response)
    _determine_buggy(node, response, has_csv_submission)

    if not node.is_buggy:
        _validate_format_with_retry(agent, node)

    if node.is_buggy:
        node.metric = WorstMetricValue()
    else:
        _validate_metric_direction(agent, node, response)
        if not node.is_buggy:
            _check_data_leakage(agent, node, response)

    status = "FAIL" if node.is_buggy else "PASS"
    logger.info("[parse] node %s: %s | metric=%s", node.id, status, node.metric.value)
    _save_to_global_memory(agent, node)
    return node
