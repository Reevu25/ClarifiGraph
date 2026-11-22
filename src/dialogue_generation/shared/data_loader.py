"""
Data loading and preparation utilities.

Loads graph collections, CoQA story records, builds ambiguity trees,
and saves story text files.  Used by orchestrators and pipeline steps.
"""

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from ..config import DEFAULT_COQA_PATH
from .json_utils import load_json, save_json

Graph = Dict[str, List[List[str]]]
GraphCollection = Dict[str, Graph]
StoryRecord = Dict[str, Any]


def _looks_like_single_graph(data: Any) -> bool:
    if not isinstance(data, dict) or not data:
        return False
    first_value = next(iter(data.values()))
    return isinstance(first_value, list)


def normalize_graph_collection(
    data: Any,
    default_story_id: str = "default_story_id",
) -> GraphCollection:
    if not isinstance(data, dict):
        raise ValueError("Graph JSON must be a dictionary.")

    if _looks_like_single_graph(data):
        return {default_story_id: data}

    normalized: GraphCollection = {}
    for story_id, graph in data.items():
        if not isinstance(graph, dict):
            raise ValueError(
                f"Graph for story '{story_id}' must be a dictionary of nodes to edges."
            )
        normalized[str(story_id)] = graph
    return normalized


def load_graph_collection(
    graph_path: Path,
    default_story_id: str = "default_story_id",
) -> GraphCollection:
    data = load_json(graph_path)
    return normalize_graph_collection(data, default_story_id=default_story_id)


def filter_graphs_by_story_ids(
    graphs: GraphCollection,
    story_ids: Optional[Iterable[str]] = None,
) -> GraphCollection:
    if story_ids is None:
        return graphs

    requested_ids = [str(story_id) for story_id in story_ids]
    missing = [story_id for story_id in requested_ids if story_id not in graphs]
    if missing:
        raise KeyError(f"Story IDs not found in graph JSON: {missing}")

    return {story_id: graphs[story_id] for story_id in requested_ids}


# The CoQA train file is ~50 MB and every pipeline step needs a story's text, so it
# is parsed once per process and kept here, keyed by resolved path. Only the fields
# callers read are kept (questions/answers are dropped), so the cache stays small.
_COQA_KEPT_FIELDS = ("id", "source", "filename", "name", "story")
_COQA_CACHE: Dict[str, List[StoryRecord]] = {}


def load_coqa_entries(coqa_path: Path = DEFAULT_COQA_PATH) -> List[StoryRecord]:
    """Return CoQA entries as ``{id, source, filename, name, story}`` dicts, in file order.

    Cached per process: the file is read only on the first call for a given path.
    Treat the returned list and its dicts as read-only — they are shared.
    """
    cache_key = str(Path(coqa_path).resolve())
    cached = _COQA_CACHE.get(cache_key)
    if cached is not None:
        return cached

    data = load_json(Path(coqa_path))
    if not isinstance(data, dict) or "data" not in data:
        raise ValueError("CoQA file must contain a top-level 'data' array.")

    entries = data["data"]
    if not isinstance(entries, list):
        raise ValueError("CoQA 'data' field must be a list.")

    trimmed = [
        {k: e[k] for k in _COQA_KEPT_FIELDS if k in e} if isinstance(e, dict) else e
        for e in entries
    ]
    _COQA_CACHE[cache_key] = trimmed
    return trimmed


def story_id_to_index(story_id: str, one_based: bool = False) -> int:
    try:
        numeric_story_id = int(str(story_id))
    except ValueError as exc:
        raise ValueError(
            f"Story ID '{story_id}' is not numeric, so it cannot index into CoQA data."
        ) from exc

    return numeric_story_id - 1 if one_based else numeric_story_id


def find_coqa_index_by_id(story_id: str, coqa_entries: List[StoryRecord]) -> Optional[int]:
    target = str(story_id)
    for idx, record in enumerate(coqa_entries):
        if isinstance(record, dict) and str(record.get("id")) == target:
            return idx
    return None


def get_coqa_record_for_story_id(
    story_id: str,
    coqa_entries: List[StoryRecord],
    one_based: bool = False,
) -> StoryRecord:
    # Prefer CoQA `id`-string match (new graph.json format).
    matched_index = find_coqa_index_by_id(story_id, coqa_entries)
    if matched_index is not None:
        record = coqa_entries[matched_index]
        if not isinstance(record, dict):
            raise ValueError(f"CoQA entry at index {matched_index} is not a JSON object.")
        return record

    # Fall back to numeric-index lookup (legacy format).
    index = story_id_to_index(story_id, one_based=one_based)
    if index < 0 or index >= len(coqa_entries):
        raise IndexError(
            f"Story ID '{story_id}' did not match any CoQA `id` and resolved to index "
            f"{index}, which is outside CoQA bounds (0 to {len(coqa_entries) - 1})."
        )

    record = coqa_entries[index]
    if not isinstance(record, dict):
        raise ValueError(f"CoQA entry at index {index} is not a JSON object.")
    return record


def extract_story_texts(
    story_ids: Iterable[str],
    coqa_entries: List[StoryRecord],
    one_based: bool = False,
) -> Dict[str, StoryRecord]:
    story_payload: Dict[str, StoryRecord] = {}

    for story_id in story_ids:
        record = get_coqa_record_for_story_id(
            str(story_id),
            coqa_entries,
            one_based=one_based,
        )
        story_payload[str(story_id)] = {
            "story_id": str(story_id),
            "coqa_index": story_id_to_index(str(story_id), one_based=one_based),
            "coqa_id": record.get("id"),
            "source": record.get("source"),
            "filename": record.get("filename") or record.get("name"),
            "story": record.get("story", ""),
        }

    return story_payload


def build_ambiguity_trees(graphs: GraphCollection) -> Dict[str, Any]:
    from ..kg_pipeline.step1_ambiguity_detection.algo import process_story

    all_results: Dict[str, Any] = {}
    for story_id, graph in graphs.items():
        result = process_story(graph, story_id)
        all_results.update(result)
    return all_results


def prepare_pipeline_inputs(
    graph_path: Path,
    coqa_path: Path = DEFAULT_COQA_PATH,
    story_ids: Optional[Iterable[str]] = None,
    one_based_story_ids: bool = False,
) -> Dict[str, Any]:
    graphs = load_graph_collection(graph_path)
    graphs = filter_graphs_by_story_ids(graphs, story_ids=story_ids)

    coqa_entries = load_coqa_entries(coqa_path)
    ambiguity_trees = build_ambiguity_trees(graphs)
    story_records = extract_story_texts(
        graphs.keys(),
        coqa_entries,
        one_based=one_based_story_ids,
    )

    return {
        "graphs": graphs,
        "ambiguity_trees": ambiguity_trees,
        "stories": story_records,
    }


def save_story_text_files(stories: Dict[str, StoryRecord], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for story_id, record in stories.items():
        story_path = output_dir / f"story_{story_id}.txt"
        story_path.write_text(record.get("story", ""), encoding="utf-8")
