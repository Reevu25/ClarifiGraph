"""
Tree-to-text visualization — renders ambiguity trees as formatted text
with box-drawing characters and emoji markers.

Supports both tree JSON and dialogue JSONL as input formats.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, TextIO


def _is_dialogue_record(record: Dict[str, Any]) -> bool:
    return (
        isinstance(record, dict)
        and "story_id" in record
        and "target_relation" in record
        and "dialogue" in record
        and isinstance(record["dialogue"], list)
    )


def _build_tree_from_dialogue_jsonl(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    tree: Dict[str, Any] = {}

    for record in records:
        if not _is_dialogue_record(record):
            continue

        story_id = str(record.get("story_id", "UNKNOWN_STORY"))
        relation = str(record.get("target_relation", "UNKNOWN_RELATION"))
        dialogue = record.get("dialogue", [])

        if len(dialogue) < 2:
            continue

        initial_question = dialogue[0].get("text", "N/A")
        first_assistant = dialogue[1].get("text", "N/A")

        story_bucket = tree.setdefault(story_id, {})
        if relation not in story_bucket:
            story_bucket[relation] = {
                "initial_question": initial_question,
                "clarification_question": first_assistant,
                "user": {},
            }

        current_node = story_bucket[relation]

        index = 2
        while index + 1 < len(dialogue):
            user_turn = dialogue[index]
            assistant_turn = dialogue[index + 1]

            user_text = user_turn.get("text", "UNKNOWN REPLY")
            assistant_text = assistant_turn.get("text", "N/A")

            child = current_node.setdefault("user", {}).setdefault(
                user_text,
                {
                    "user_reply": user_text,
                },
            )

            is_final_answer_turn = index + 2 >= len(dialogue)

            if is_final_answer_turn:
                child["ambiguous"] = False
                child["final_answer_text"] = assistant_text
            else:
                child["ambiguous"] = True
                child["clarification_question"] = assistant_text
                child.setdefault("user", {})
                current_node = child

            index += 2

    return tree


def load_input_data(input_path: Path) -> Dict[str, Any]:
    try:
        with input_path.open("r", encoding="utf-8") as file_obj:
            data = json.load(file_obj)

        if not isinstance(data, dict):
            raise ValueError("Input JSON must be a dictionary/tree at top level.")
        return data

    except json.JSONDecodeError:
        records: List[Dict[str, Any]] = []
        with input_path.open("r", encoding="utf-8") as file_obj:
            for line_number, raw_line in enumerate(file_obj, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSONL at line {line_number}: {exc}"
                    ) from exc

                if not isinstance(obj, dict):
                    raise ValueError(
                        f"Invalid JSONL object at line {line_number}: expected JSON object"
                    )
                records.append(obj)

        if not records:
            raise ValueError("Input file is empty or has no valid JSON/JSONL content.")

        dialogue_like = [_is_dialogue_record(r) for r in records]
        if any(dialogue_like):
            return _build_tree_from_dialogue_jsonl(records)

        if len(records) == 1:
            return records[0]

        raise ValueError(
            "Could not infer input format. Provide either a tree JSON object or dialogue-style JSONL records."
        )


def _write_prior_turns(node: Dict[str, Any], file_obj: TextIO, content_prefix: str) -> None:
    """Render a node's shared prior-context block (Step 2a) as Q/A pairs.

    Prior turns are branch-independent and stored once on the relation root, so
    this is called only at the root, not per branch.
    """
    prior_turns = node.get("prior_turns")
    if not isinstance(prior_turns, list) or not prior_turns:
        return
    idx = 0
    i = 0
    while i + 1 < len(prior_turns):
        idx += 1
        q = prior_turns[i].get("text", "") if isinstance(prior_turns[i], dict) else ""
        a = prior_turns[i + 1].get("text", "") if isinstance(prior_turns[i + 1], dict) else ""
        file_obj.write(f"{content_prefix}├── \U0001f4dc Prior {idx} Q: \"{q}\"\n")
        file_obj.write(f"{content_prefix}├── \U0001f4dc Prior {idx} A: \"{a}\"\n")
        i += 2


def save_tree_diagram(
    node: Dict[str, Any],
    file_obj: TextIO,
    prefix: str = "",
    is_last: bool = True,
    is_root: bool = False,
) -> None:
    connector = "\u2514\u2500\u2500 " if is_last else "\u251c\u2500\u2500 "
    child_prefix = "    " if is_last else "\u2502   "

    if is_root:
        file_obj.write(
            f"{prefix}{connector}\u2753 Initial Q: \"{node.get('initial_question', 'N/A')}\"\n"
        )
        file_obj.write(
            f"{prefix}{child_prefix}\u2514\u2500\u2500 \u2753 Clarification: \"{node.get('clarification_question', 'N/A')}\"\n"
        )

        # Prior context turns (Step 2a) are branch-independent \u2014 render the single
        # shared block once here, under the relation root, not per branch.
        _write_prior_turns(node, file_obj, prefix + child_prefix + "    ")

        if "user" in node:
            keys = list(node["user"].keys())
            for index, key in enumerate(keys):
                save_tree_diagram(
                    node["user"][key],
                    file_obj,
                    prefix + child_prefix + "    ",
                    index == len(keys) - 1,
                    is_root=False,
                )
        return

    user_reply = node.get("user_reply", "UNKNOWN REPLY")
    file_obj.write(f"{prefix}{connector}\U0001f5e3\ufe0f Reply: \"{user_reply}\"\n")

    content_prefix = prefix + child_prefix

    if node.get("ambiguous"):
        clarification = node.get("clarification_question", "N/A")
        file_obj.write(f"{content_prefix}\u2514\u2500\u2500 \u2753 Clarification: \"{clarification}\"\n")

        if "user" in node:
            keys = list(node["user"].keys())
            for index, key in enumerate(keys):
                save_tree_diagram(
                    node["user"][key],
                    file_obj,
                    content_prefix + "    ",
                    index == len(keys) - 1,
                    is_root=False,
                )
    else:
        final_answer = node.get("final_answer_text", "N/A")
        file_obj.write(f"{content_prefix}\u2514\u2500\u2500 \u2705 FINAL: \"{final_answer}\"\n")


def write_visualization(final_output: Dict[str, Any], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as file_obj:
        for story_id, relations in final_output.items():
            file_obj.write(f"root: {story_id}\n")
            for relation_name, relation_data in relations.items():
                file_obj.write(f"\u2514\u2500\u2500 {relation_name}\n")
                save_tree_diagram(
                    relation_data,
                    file_obj,
                    prefix="    ",
                    is_last=True,
                    is_root=True,
                )
                file_obj.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert ambiguity-tree JSON into a formatted text visualization."
    )
    parser.add_argument(
        "input_json",
        type=Path,
        help=(
            "Path to input file. Supports tree JSON (.json) or dialogue JSONL (.jsonl)."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("final_tree_visualization.txt"),
        help="Path to the output text file. Default: final_tree_visualization.txt",
    )
    parser.add_argument(
        "--print",
        action="store_true",
        help="Print generated output to console after writing file.",
    )

    args = parser.parse_args()

    final_output = load_input_data(args.input_json)

    write_visualization(final_output, args.output)
    print(f"Visualization saved to: {args.output}")

    if args.print:
        print("\n" + "=" * 60)
        print(args.output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
