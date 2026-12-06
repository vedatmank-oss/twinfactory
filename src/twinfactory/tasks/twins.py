"""Twin builder: one edit that flips the answer, everything else identical (Task 9)."""
from __future__ import annotations

import random

from twinfactory.scene.mutations import MutationError, apply_mutation, candidate_mutations
from twinfactory.schemas import QAItem, SceneSpec, TwinPair
from twinfactory.tasks.programs import PROGRAMS, NotApplicable, answer_for, evidence_for, get_program


def make_twin(spec: SceneSpec, item: QAItem, rng: random.Random,
              max_candidates: int = 80) -> tuple[SceneSpec, QAItem, TwinPair] | None:
    """Find a single-edit mutation whose recomputed answer differs from the base answer.

    The twin item keeps the same question text and params. Its answer is recomputed by the
    answer engine on the mutated scene, so it is correct by construction. Returns None if no
    valid mutation changes the answer.
    """
    if item.task_type not in PROGRAMS:  # e.g. probe items have no program
        return None
    prog = get_program(item.task_type)
    focus = set(item.evidence.nodes)
    for m in candidate_mutations(spec, rng, focus)[:max_candidates]:
        try:
            twin_spec = apply_mutation(spec, m)
            if not prog.eligible(twin_spec):
                continue
            new_answer = answer_for(twin_spec, prog.name, item.params)
        except (MutationError, NotApplicable, ValueError):
            continue
        if new_answer == item.answer or (new_answer == "" and item.answer_type == "node_list"):
            continue  # unchanged answer, or an empty-set answer (ambiguous to ask and to grade)
        twin_item = item.model_copy(deep=True)
        twin_item.item_id = f"{item.item_id}-tw"
        twin_item.scene_id = twin_spec.scene_id
        twin_item.answer = new_answer
        twin_item.twin_of = item.item_id
        twin_item.evidence = evidence_for(twin_spec, prog.name, item.params)
        twin_item.evidence_boxes = []
        twin_item.meta = {**item.meta, "mutation": m.model_dump(exclude_none=True)}
        pair = TwinPair(
            pair_id=f"{item.item_id}-pair", base_scene_id=spec.scene_id,
            twin_scene_id=twin_spec.scene_id, base_item_id=item.item_id,
            twin_item_id=twin_item.item_id, mutation=m,
            base_answer=item.answer, twin_answer=new_answer,
        )
        return twin_spec, twin_item, pair
    return None
