"""Node selection: UCT select, get_exploration_weight, get_top_k_nodes_global, select_from_top_k_weighted, select_with_soft_switch."""

import logging
import random
import time
from typing import List

from engine.search_node import SearchNode
from engine.conditions import should_trigger_branch_fusion
logger = logging.getLogger("MLEvolve")


def _piecewise_decay(t, initial_C=1.414, T1=100, T2=200, alpha=0.01, lower_bound=0.7):
    """Piecewise decay: initial_C until T1, linear to lower_bound by T2, then lower_bound."""
    if t < T1:
        return initial_C
    elif T1 <= t <= T2:
        return max(initial_C - alpha * (t - T1), lower_bound)
    else:
        return lower_bound


def _compute_exploration_constant(agent):
    """Compute exploration constant C from search progress (piecewise decay)."""
    dcfg = agent.cfg.agent.decay
    n1 = agent.scfg.num_drafts * (agent.scfg.num_improves ** 2)
    n2 = round(agent.acfg.steps * dcfg.phase_ratios[0])
    t1 = min(n1, n2)
    t2 = round(agent.acfg.steps * dcfg.phase_ratios[1])
    return _piecewise_decay(
        t=agent.current_step,
        initial_C=dcfg.exploration_constant,
        T1=t1,
        T2=t2,
        alpha=dcfg.alpha,
        lower_bound=dcfg.lower_bound,
    )


def select(agent, node: SearchNode) -> SearchNode | None:
    """Choose a node by UCT, backtracking out of branches with only skipped children."""
    exhausted = set()
    locked_draft = None
    aggregation_considered = False

    while node is not None:
        root = agent.is_root(node)
        if not node.execution_skipped:
            if node.is_terminal:
                return node

            children = [
                child for child in node.children
                if not child.execution_skipped and child not in exhausted and (not root or not child.lock)
            ]
            at_limit = node.reached_child_limit(scfg=agent.scfg)
            prefer_child = (node.is_buggy and node.is_debug_success) or node.continue_improve
            if not at_limit and (not children or not prefer_child):
                logger.info("[select] → node %s (method=expand)", node.id)
                return node
            if at_limit and root and not aggregation_considered:
                aggregation_considered = True
                if (
                    getattr(agent.acfg, "use_aggregation", True)
                    and should_trigger_branch_fusion(agent)
                    and random.random() < agent.acfg.branch_fusion_trigger_prob
                ):
                    logger.info("Root node %s reached its draft limit, triggering aggregation", node.id)
                    return node
            if children:
                C = _compute_exploration_constant(agent)
                node = max(children, key=lambda child: child.uct_value(exploration_constant=C))
                if root and node.stage in ("draft", "fusion_draft"):
                    node.lock = True
                    locked_draft = node
                continue
            if root and not exhausted and not any(child.execution_skipped for child in node.children):
                # Preserve the existing root fallback while drafts are in flight.
                logger.info("[select] → node %s (method=forced_return, all children locked)", node.id)
                return node

        if root:
            break
        exhausted.add(node)
        if node is locked_draft:
            node.lock = False
            locked_draft = None
        node = node.parent

    logger.info("[select] No available node to expand")
    return None


def get_exploration_weight(time_elapsed: float, total_time: float,
                           switch_start: float = 0.5,
                           switch_end: float = 0.7,
                           min_weight: float = 0.2) -> float:
    """Exploration weight: 1.0 until switch_start, linear decay to min_weight by switch_end."""
    time_progress = time_elapsed / total_time

    if time_progress < switch_start:
        return 1.0
    elif time_progress < switch_end:
        decay_progress = (time_progress - switch_start) / (switch_end - switch_start)
        return 1.0 - (1.0 - min_weight) * decay_progress
    else:
        return min_weight


def get_top_k_nodes_global(agent, k: int, max_from_same_branch: int) -> List[dict]:
    """Select top-k nodes globally with branch diversity (recomputed each call). Returns list of {node, branch_id, metric, rank}."""
    all_nodes = []
    for branch_id in agent.branch_all_nodes:
        for node in agent.branch_all_nodes[branch_id]:
            if not node.is_buggy and node.metric is not None and node.metric.value is not None:
                all_nodes.append(node)

    if not all_nodes:
        logger.warning("No valid nodes found for Top-K selection")
        return []

    maximize = agent.metric_maximize
    all_nodes.sort(
        key=lambda n: n.metric.value,
        reverse=maximize
    )

    logger.info(f"Total valid nodes: {len(all_nodes)}, requesting Top-{k}")

    selected = []
    branch_count = {}

    for node in all_nodes:
        if len(selected) >= k:
            break

        branch_id = node.branch_id
        current_count = branch_count.get(branch_id, 0)

        if current_count >= max_from_same_branch:
            logger.debug(f"Branch {branch_id} reached limit ({max_from_same_branch}), skipping node with metric={node.metric.value:.4f}")
            continue

        selected.append({
            'node': node,
            'branch_id': branch_id,
            'metric': node.metric.value,
            'rank': len(selected) + 1
        })
        branch_count[branch_id] = current_count + 1

    if selected:
        branch_distribution = {}
        for item in selected:
            bid = item['branch_id']
            branch_distribution[bid] = branch_distribution.get(bid, 0) + 1

        metrics_str = ", ".join([f"Rank{item['rank']}={item['metric']:.4f}(B{item['branch_id']})" for item in selected])
        logger.info(f"📊 Top-{len(selected)} selected: {metrics_str}")
        logger.info(f"📊 Branch distribution: {branch_distribution}")

    return selected


def select_from_top_k_weighted(agent, top_k_nodes: List[dict]) -> SearchNode:
    """Weighted random choice from top-k nodes (weight = 1/rank)."""
    if not top_k_nodes:
        return select(agent, agent.virtual_root)

    weights = [1.0 / item['rank'] for item in top_k_nodes]
    total_weight = sum(weights)
    probabilities = [w / total_weight for w in weights]
    selected = random.choices(top_k_nodes, weights=probabilities)[0]

    logger.info(f"🎯 Selected: Rank{selected['rank']} (Branch {selected['branch_id']}, "
                f"metric={selected['metric']:.4f}, prob={probabilities[top_k_nodes.index(selected)]:.1%})")

    return selected['node']


def select_with_soft_switch(agent) -> SearchNode | None:
    """Soft switch: exploration (UCT) vs exploitation (Top-K) by time progress."""
    if agent.search_start_time is None:
        logger.info("📊 Search not started yet, using standard UCT")
        return select(agent, agent.virtual_root)

    time_elapsed = time.time() - agent.search_start_time
    total_time = agent.acfg.time_limit
    time_progress = time_elapsed / total_time

    scfg = agent.scfg

    exploration_weight = get_exploration_weight(
        time_elapsed, total_time,
        switch_start=scfg.explore_switch_start,
        switch_end=scfg.explore_switch_end,
        min_weight=scfg.min_exploration_weight,
    )

    if random.random() < exploration_weight:
        mode = "uct"
        logger.info(f"📊 Exploration mode (weight={exploration_weight:.2%}, "
                   f"time={time_progress:.1%})")
        selected = select(agent, agent.virtual_root)
        if selected is None and scfg.min_exploration_weight < 1.0:
            mode = "topk_fallback"
            logger.info("No UCT candidates available, checking remaining Top-K capacity")
    else:
        mode = "topk"
        selected = None
        logger.info(f"🎯 Exploitation mode (weight={1-exploration_weight:.2%}, "
                   f"time={time_progress:.1%})")

    if mode in ("topk", "topk_fallback"):
        if time_progress < scfg.explore_switch_end:
            k = scfg.topk_early_k
            max_from_same_branch = scfg.topk_early_max_per_branch
            phase = f"early-mid (<{scfg.explore_switch_end:.0%})"
        else:
            k = scfg.topk_late_k
            max_from_same_branch = scfg.topk_late_max_per_branch
            phase = f"late (>={scfg.explore_switch_end:.0%})"

        logger.info(f"📊 Phase: {phase}, requesting Top-{k} (max {max_from_same_branch} per branch)")

        top_k_nodes = get_top_k_nodes_global(
            agent,
            k=k,
            max_from_same_branch=max_from_same_branch
        )

        if not top_k_nodes:
            if mode == "topk":
                logger.warning("No valid Top-K nodes found, fallback to standard UCT")
                mode = "uct_fallback"
                selected = select(agent, agent.virtual_root)
        else:
            available_nodes = [
                item for item in top_k_nodes
                if not item['node'].reached_child_limit(agent.scfg, for_topk=True)
            ]

            if available_nodes:
                selected = select_from_top_k_weighted(agent, available_nodes)
                logger.info(f"✅ Selected unexpanded Top-K node {selected.id} (from {len(available_nodes)}/{len(top_k_nodes)} available)")
                selected._topk_triggered = True
            elif mode == "topk":
                logger.info(f"⚠️ All Top-{len(top_k_nodes)} nodes fully expanded, will apply UCT from selected node")
                selected_node = select_from_top_k_weighted(agent, top_k_nodes)
                logger.info(f"Selected fully expanded node {selected_node.id}, applying UCT from it")
                selected = select(agent, selected_node)
                if selected is not None and selected.branch_id == selected_node.branch_id:
                    selected._topk_triggered = True

    return selected
