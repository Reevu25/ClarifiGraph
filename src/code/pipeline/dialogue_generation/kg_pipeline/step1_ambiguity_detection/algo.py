"""
Core ambiguity detection algorithm — v2.

This keeps the same public API and output schema as the original Step 1,
but swaps in the Claude/Aritra graph-disambiguation logic:

- component extraction that preserves purely cyclic islands
- centroid-based clarification entry points inside components
- dynamic reachability on cyclic graphs
- convergent-path collapse to remove structurally spurious forks
"""

import json
import os
from typing import Dict, List

from .clarify_all_ambiguity import clarifyAmbiguity2
from .component_extractor import split_into_components
from .tree_collapse import (
    collapse_convergent_paths,
    collapse_redundant_subforks,
    collapse_self_recurrence,
    dedup_answer_options,
)


StoryGraph = Dict[str, List[List[str]]]


def _find_ambiguous_relations(graph: StoryGraph) -> List[str]:
    """Return relation names that appear under more than one source node."""
    sources_per_relation: Dict[str, set[str]] = {}
    for source_node, edges in graph.items():
        for _target_node, relation in edges:
            sources_per_relation.setdefault(relation, set()).add(source_node)

    return [relation for relation, sources in sources_per_relation.items() if len(sources) > 1]


def _components_containing_relation(
    components: Dict[str, StoryGraph],
    relation: str,
) -> List[str]:
    """Return component roots whose subgraph contains the target relation."""
    matching_roots: List[str] = []
    for root, sub_graph in components.items():
        for _node, edges in sub_graph.items():
            if any(edge_relation == relation for _child, edge_relation in edges):
                matching_roots.append(root)
                break
    return matching_roots


def process_story(graph: StoryGraph, story_id: str) -> Dict[str, dict]:
    """
    Process a single story graph and return the Step 1 ambiguity tree.

    Output format intentionally matches the legacy Step 1 structure so that
    Step 2+ can consume it unchanged.
    """
    final_output: Dict[str, dict] = {story_id: {}}

    relation_list = _find_ambiguous_relations(graph)
    components = split_into_components(graph)

    for relation_name in relation_list:
        candidate_components = _components_containing_relation(components, relation_name)

        # Entities that are a *subject* of this relation in the story graph. Used by
        # the drift-dedup pass to tell genuine direct sources (always kept) from
        # multi-hop navigation waypoints (de-duplicated when they add no new answer).
        direct_subjects = frozenset(
            source_node
            for source_node, edges in graph.items()
            for _target_node, edge_relation in edges
            if edge_relation == relation_name
        )

        if len(candidate_components) != 1:
            # Multi-component relation. Naively wrapping every component behind a
            # "[component_root, @@start]" choice produces a redundant clarification
            # turn whenever the component is *itself* ambiguous: the user picks the
            # component root, then is immediately re-clarified inside it (e.g.
            # "Fred Barton or Irving Kahn?" -> pick Fred Barton -> "Fred Barton or
            # Hubert?"). To avoid that, an internally-ambiguous component has its own
            # root clarification options spliced directly into the top-level fork;
            # only components that resolve unambiguously keep a single labeled option.
            spliced_options: List[List[str]] = []
            spliced_user: Dict[str, dict] = {}

            def _add_option(label: str, edge_label: str, node: dict) -> None:
                # De-collide keys across components (disjoint by construction, so a
                # collision is unexpected, but keep the tree well-formed if it happens).
                key = label
                suffix = 2
                while key in spliced_user:
                    key = f"{label} ({suffix})"
                    suffix += 1
                spliced_options.append([key, edge_label])
                spliced_user[key] = node

            for component_root in candidate_components:
                try:
                    subtree = clarifyAmbiguity2(
                        component_root,
                        components[component_root],
                        relation_name,
                    )
                except Exception as exc:
                    print(
                        f"Error for story '{story_id}', relation '{relation_name}', "
                        f"component '{component_root}': {exc}"
                    )
                    continue

                if isinstance(subtree, dict) and subtree.get("ambiguous") is True:
                    sub_options = subtree.get("clarificationOptions", [])
                    sub_user = subtree.get("user", {})
                    for option in sub_options:
                        opt_label = option[0]
                        opt_edge = option[1] if len(option) > 1 else "@@start"
                        _add_option(opt_label, opt_edge, sub_user.get(opt_label))
                else:
                    _add_option(component_root, "@@start", subtree)

            relation_tree: dict = {
                "ambiguous": True,
                "clarificationOptions": spliced_options,
                "user": spliced_user,
            }

            relation_tree = collapse_convergent_paths(relation_tree)
            relation_tree = collapse_redundant_subforks(relation_tree)
            relation_tree = collapse_self_recurrence(relation_tree)
            relation_tree = dedup_answer_options(relation_tree, direct_subjects)
            final_output[story_id][relation_name] = relation_tree
        else:
            component_root = candidate_components[0]
            try:
                relation_tree = clarifyAmbiguity2(
                    component_root,
                    components[component_root],
                    relation_name,
                )
                relation_tree = collapse_convergent_paths(relation_tree)
                relation_tree = collapse_redundant_subforks(relation_tree)
                relation_tree = collapse_self_recurrence(relation_tree)
                relation_tree = dedup_answer_options(relation_tree, direct_subjects)
                final_output[story_id][relation_name] = relation_tree
            except Exception as exc:
                print(f"Error for story '{story_id}', relation '{relation_name}': {exc}")

    return final_output


def main() -> None:
    """
    Main function to process N stories from graph.json.

    Preserves the original standalone script behavior for backward
    compatibility.
    """
    with open("graph.json", "r", encoding="utf-8") as file_obj:
        data = json.load(file_obj)

    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    is_single_graph = False
    if data:
        first_value = next(iter(data.values()))
        if isinstance(first_value, list):
            is_single_graph = True

    if is_single_graph:
        print("Processing single story (backward compatibility mode)...")
        story_id = "default_story_id"
        result = process_story(data, story_id)

        output_file = os.path.join(output_dir, f"{story_id}_output.json")
        with open(output_file, "w", encoding="utf-8") as file_obj:
            json.dump(result, file_obj, indent=4)
        print(f"Output saved to: {output_file}")

        with open("alog_opt2.json", "w", encoding="utf-8") as file_obj:
            json.dump(result, file_obj, indent=4)
        print("Output also saved to: alog_opt2.json")
        return

    print(f"Processing {len(data)} stories...")
    all_results: Dict[str, dict] = {}

    for story_id, graph in data.items():
        print(f"Processing story: {story_id}")
        result = process_story(graph, story_id)
        all_results.update(result)

        output_file = os.path.join(output_dir, f"{story_id}_output.json")
        with open(output_file, "w", encoding="utf-8") as file_obj:
            json.dump(result, file_obj, indent=4)
        print(f"  Output saved to: {output_file}")

    combined_output_file = os.path.join(output_dir, "all_stories_output.json")
    with open(combined_output_file, "w", encoding="utf-8") as file_obj:
        json.dump(all_results, file_obj, indent=4)
    print(f"\nCombined output saved to: {combined_output_file}")

    with open("alog_opt2.json", "w", encoding="utf-8") as file_obj:
        json.dump(all_results, file_obj, indent=4)
    print("Combined output also saved to: alog_opt2.json")


if __name__ == "__main__":
    main()
