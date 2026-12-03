import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from agents.draft_agent import plan_initial_draft
from engine.agent_search import AgentSearch as Agent
from engine.executor import Interpreter
from engine.search_node import Journal
from omegaconf import OmegaConf
from rich.status import Status
from config import load_task_desc, prep_agent_workspace, save_run, load_cfg
from utils.visualization import journal_to_string_tree
from utils.seed import set_global_seed
from engine.coldstart import build_guidance_description
from utils.logging_config import setup_logging
import torch



def run():
    workspace_record = os.environ.pop("MLEVOLVE_WORKSPACE_RECORD", None)
    cfg = load_cfg()
    if cfg.torch_hub_dir:
        torch.hub.set_dir(cfg.torch_hub_dir)
    set_global_seed(cfg.agent.seed)
    logger = setup_logging(cfg)
    logger.info(f'Starting run "{cfg.exp_name}"')

    task_desc = load_task_desc(cfg)

    if cfg.coldstart.use_coldstart:
        logger.info("Loading guidance from knowledge base")
        cfg.coldstart.description = build_guidance_description(cfg)
        logger.info(f"Guidance description: {cfg.coldstart.description}")

    with Status("Preparing agent workspace (copying and extracting files) ..."):
        prep_agent_workspace(cfg)
    if workspace_record:
        Path(workspace_record).write_text(f"{cfg.workspace_dir}\n", encoding="utf-8")

    journal = Journal()
    agent = Agent(
        task_desc=task_desc,
        cfg=cfg,
        journal=journal,
    )

    interpreter = Interpreter(
        cfg.workspace_dir, **OmegaConf.to_container(cfg.exec), cfg=cfg  # type: ignore
    )

    status = Status("[green]Generating code...")

    def exec_callback(*args, **kwargs):
        status.update("[magenta]Executing code...")
        res = interpreter.run(*args, **kwargs)
        status.update("[green]Generating code...")
        return res

    def step_task(node=None):
        if node:
            logger.info(f"[step_task] Processing node: {node.id}")
        else:
            logger.info(f"[step_task] Processing virtual root node.")
        return agent.step(exec_callback=exec_callback, node=node)

    max_workers = interpreter.max_parallel_run
    total_steps = cfg.agent.steps
    initial_draft_count = min(cfg.agent.initial_drafts, cfg.agent.search.num_drafts, total_steps)
    logger.info("Execution workers: %d. Initial drafts: %d.", max_workers, initial_draft_count)

    executor = ThreadPoolExecutor(max_workers=max_workers)
    draft_workers = ThreadPoolExecutor(max_workers=max(1, initial_draft_count))
    interrupted = False
    try:
        pending = set()
        completed = 0
        initial_results = []
        if initial_draft_count > 0:
            agent.update_data_preview()
            agent.search_start_time = time.time()
            completed, initial_results = run_initial_drafts(
                agent, cfg, initial_draft_count, draft_workers, executor,
                exec_callback, pending, logger,
            )

        slots = min(max_workers, total_steps - completed) - len(pending)
        for slot in range(slots):
            node = initial_results[slot] if slot < len(initial_results) else None
            pending.add(executor.submit(step_task, node))

        while completed < total_steps and pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED, timeout=1.0)
            next_nodes = []
            for future in done:
                try:
                    node = future.result()
                except Exception:
                    logger.exception("Search step failed")
                    next_nodes.append(None)
                    continue
                if node is None:
                    logger.info("No available search node")
                else:
                    next_nodes.append(node)

            if done:
                completed = save_progress(agent, cfg)
                capacity = min(max_workers, total_steps - completed) - len(pending)
                for node in next_nodes[:max(0, capacity)]:
                    pending.add(executor.submit(step_task, node))
                logger.info("Progress: %d/%d steps completed, %d tasks running", completed, total_steps, len(pending))
                if completed == total_steps:
                    logger.info(journal_to_string_tree(journal))
    except KeyboardInterrupt:
        interrupted = True
        logger.info("KeyboardInterrupt received, terminating subprocesses")
        interpreter.terminate_all_subprocesses()
        raise
    finally:
        draft_workers.shutdown(wait=not interrupted, cancel_futures=interrupted)
        executor.shutdown(wait=not interrupted, cancel_futures=interrupted)

    interpreter.cleanup_session(-1)


def save_progress(agent, cfg):
    with agent.journal_lock:
        save_run(cfg, agent.journal)
        return len(agent.journal) - 1


def run_initial_drafts(agent, cfg, count, draft_workers, executor, exec_callback, executions, logger):
    """Schedule plans in order, and let each completed plan enter the coding pool."""
    next_index = 1
    plans = []
    planning = draft_workers.submit(plan_initial_draft, agent, ())
    coding = {}
    completed = 0
    results = []

    while planning is not None or coding:
        active = set(coding) | executions
        if planning is not None:
            active.add(planning)
        done, _ = wait(active, return_when=FIRST_COMPLETED, timeout=1.0)

        if planning in done:
            done.remove(planning)
            try:
                plan, prompt = planning.result()
            except Exception:
                logger.exception("Initial draft %d planning failed", next_index)
            else:
                plans.append(plan)
                coding[draft_workers.submit(agent.prepare_initial_draft, plan, prompt)] = next_index
                logger.info("Initial draft %d plan ready, code generation submitted", next_index)

            next_index += 1
            planning = (
                draft_workers.submit(plan_initial_draft, agent, tuple(plans))
                if next_index <= count else None
            )

        for future in done:
            if future in coding:
                index = coding.pop(future)
                try:
                    node, prompt = future.result()
                except Exception:
                    logger.exception("Initial draft %d code generation or review failed", index)
                    continue
                agent.register_initial_draft(node, prompt)
                executions.add(executor.submit(agent.execute_deferred_node, node, exec_callback))
                logger.info("Initial draft %d code reviewed, execution submitted for node %s", index, node.id)
            else:
                executions.remove(future)
                try:
                    results.append(future.result())
                except Exception:
                    logger.exception("Initial draft execution failed")
                completed = save_progress(agent, cfg)

    agent.current_step = len(agent.journal)
    return completed, results


if __name__ == "__main__":
    run()
