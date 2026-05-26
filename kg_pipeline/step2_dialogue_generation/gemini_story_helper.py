"""
Gemini-powered multi-turn dialogue generation from ambiguity trees.

Uses 4 prompt templates (initial question, clarification question,
user reply, final answer) and DFS traversal to generate complete
conversational disambiguation datasets.
"""

import json
import random
from copy import deepcopy
from typing import Any, Callable, Dict, Iterable, List, Optional

from ...config import DEFAULT_GEMINI_FLASH_MODEL
from ...shared.env_utils import resolve_gemini_api_key
from ...shared.gemini_client import (
    build_gemini_groq_fallback_client,
    configure_gemini_model,
    gemini_llm_call,
)


DialogueTurn = Dict[str, str]
DialogueRecord = Dict[str, Any]
Graph = Dict[str, List[List[str]]]
AmbiguityTree = Dict[str, Any]
QuestionBank = Dict[str, Dict[str, Any]]


DATASET: List[DialogueRecord] = []


class GeminiStoryHelper:
    INITIAL_QUESTION_TEMPLATE = """
You are a dataset generation system.
Your task is to generate ONLY a single user question.
The question must be ambiguous. Given the story, it should not be a question with a single clear answer from the text.

Context (story):
{story}

Target relation:
{rel}

Task:
Generate the FIRST question a user would ask about the relation "{rel}" after reading the story. It should be in a natural, human-like way.

Strict requirements:
- The output MUST be a QUESTION.
- The output MUST contain EXACTLY ONE question mark (?).
- The question mark MUST be the FINAL character of the output.
- The output MUST NOT contain quotation marks (' or ").
- The output MUST NOT contain extra symbols, punctuation, or commentary.
- The output MUST contain the relation {rel} in its question.
- The question MUST be ambiguous and vague.
- The question MUST NOT refer to any specific object, entity, instance, number, or occurrence.
- The question MUST be general and underspecified.
- The question MUST be as short and simple as possible.
- Use passive voice or impersonal third-person phrasing.
- Do NOT use first or second person.
- Do NOT mention the story.
- Do NOT add explanations.
- Do NOT ask multiple questions.
- Make the initial question as human-like as possible.
- Also infer the what the relation {rel} actually means before creating the question, don't use {rel} as-it-is in the question except when necessary.
- The question should NOT use the relation {rel} as-it-is, it should understand what the {rel} is all about, and then use that meaning in generating initial question.
- Take the context of the story into account to make the question more specific to the story keeping its ambiguous nature.

Output rules:
- Output ONLY the question text.
- Exactly ONE sentence.
- English only.

INCREASE THE TEMPERATURE.
"""

    CLARIFICATION_QUESTION_TEMPLATE = """
You are a dataset generation system.
Your task is to generate ONLY a clarification question.

Context (story):
{story}

Original ambiguous user question:
"{initial_question}"

Target relation under clarification:
{rel}

Available options:
{options}

Task:
Generate ONE natural, human-like clarification question that helps disambiguate the original question.

Strict requirements:
- The clarification question MUST explicitly mention ALL provided options.
- The clarification question MUST ask the user to choose exactly ONE option.
- Do NOT introduce new entities or concepts.
- Do NOT answer the question.
- Do NOT repeat the original question verbatim.
- Do NOT add explanations or extra information.
- It will just clear and connect to the original question, that's it.
- Basically after user asks ambiguous question {initial_question}, the assistant clarifies it with this to-the-point response.
- Make the clarification question as human-like as possible.
- Also infer the what the {rel} actually means before creating the question, don't use {rel} as-it-is except when necessary.

Output rules:
- Output ONLY the clarification question.
- One sentence only.
- English only.

INCREASE THE TEMPERATURE.
"""

    USER_REPLY_TEMPLATE = """
You are a dataset generation system.
Your task is to generate ONLY a short user reply.

Context (story):
{story}

Relation being clarified:
{rel}

Chosen option:
{option}

Task:
Generate a short, natural, human-like user reply that clearly selects the chosen option in a very human-like way.

Strict requirements:
- The reply MUST contain the chosen option verbatim.
- The reply MUST NOT contain any other options or values.
- The reply MUST NOT add extra words beyond what is necessary.
- The reply MUST NOT end with any punctuation.
- The reply MUST NOT contain quotation marks.
- Do NOT explain the choice.
- Do NOT introduce ANY new information other than the chosen option {option} and the relation {rel}.
- Make the reply as human-like as possible.
- Also infer the what the {rel} actually means before creating the reply, don't use {rel} as-it-is except when necessary.

Output rules:
- Output ONLY the reply text.
- One short phrase or sentence.
- NO punctuation at the end.
- English only.

INCREASE THE TEMPERATURE.
"""

    FINAL_ANSWER_TEMPLATE = """
You are a dataset generation system.
Your task is to generate ONLY the final answer.

Context (story):
{story}

Target relation:
{rel}

Resolved answer values (ALL must be used):
{values}

Task:
Generate the final answer strictly using the resolved values above in a short, natural, human-like way.

Strict requirements:
- EVERY value listed MUST appear in the output.
- NO value may be omitted.
- If there are MORE THAN ONE VALUES, write all of them joined by ',' or conjuctions like 'and', 'or'.
- If there is ONE value, output a sentence is complete and has no other extra information except for the value.
- If there are MULTIPLE values, mention ALL values in one sentence.
- Do NOT add explanations, background, or any extra information. It should have the information of the relation and the value, NOTHIN ELSE.
- Do NOT introduce new values.
- Do NOT restate the question.
- Do NOT use quotation marks.
- The output MUST NOT end with any punctuation.
- Make the final answer as human-like as possible.

Output rules:
- Output ONLY the final answer in a natural, human-like way.
- Just complete the sentence using ONLY the final answer values and the relation {rel} in natural languge WITHOUT ADDING ANYTHING ELSE.
- You can use dummy pronouns or passive sentence if you find answering directly requires more information.
- Exactly ONE sentence.
- NO punctuation at the end.
- English only.
"""

    def __init__(
        self,
        story_text: str,
        gemini_api_key: Optional[str] = None,
        model_name: str = DEFAULT_GEMINI_FLASH_MODEL,
        groq_api_keys: Optional[List[str]] = None,
        groq_model_candidates: Optional[List[str]] = None,
        dotenv_path: Optional[str] = None,
        verbose: bool = False,
        llm_client: Optional[Any] = None,
    ) -> None:
        self.story_text = story_text
        self.model_name = model_name
        self.verbose = verbose
        self.llm_call_count = 0
        if llm_client is not None:
            self.model = llm_client
        elif groq_api_keys or groq_model_candidates:
            resolved_key: Optional[str] = None
            try:
                resolved_key = resolve_gemini_api_key(gemini_api_key, dotenv_path=dotenv_path)
            except ValueError:
                resolved_key = (gemini_api_key or "").strip() or None
            self.model = build_gemini_groq_fallback_client(
                gemini_api_key=resolved_key,
                gemini_model_name=model_name,
                groq_api_keys=groq_api_keys,
                groq_models=groq_model_candidates,
                verbose=verbose,
            )
        else:
            resolved_key = resolve_gemini_api_key(gemini_api_key, dotenv_path=dotenv_path)
            self.model = configure_gemini_model(resolved_key, model_name)

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message, flush=True)

    def generate_question_from_template(
        self,
        template_string: str,
        input_dict: Dict[str, Any],
        label: str = "LLM call",
    ) -> str:
        self.llm_call_count += 1
        formatted_prompt = template_string.format(**input_dict)
        return gemini_llm_call(
            self.model,
            formatted_prompt,
            label=f"[{self.llm_call_count}] {label}",
            verbose=self.verbose,
        )

    def llm_initial_question(self, relation: str) -> str:
        return self.generate_question_from_template(
            self.INITIAL_QUESTION_TEMPLATE,
            {
                "story": self.story_text,
                "rel": relation,
            },
            label=f"Initial question for relation '{relation}'",
        )

    def llm_clarification_question(
        self,
        relation: str,
        options: List[str],
        initial_question: str,
    ) -> str:
        options_str = ", ".join(options)
        return self.generate_question_from_template(
            self.CLARIFICATION_QUESTION_TEMPLATE,
            {
                "story": self.story_text,
                "rel": relation,
                "options": options_str,
                "initial_question": initial_question,
            },
            label=f"Clarification question for relation '{relation}'",
        )

    def build_question_bank_llm(self, relations: Iterable[str]) -> QuestionBank:
        question_bank: QuestionBank = {}
        relation_list = list(relations)
        self._log(f"Building question bank for {len(relation_list)} relations")

        for index, relation in enumerate(relation_list, start=1):
            self._log(f"[QuestionBank] ({index}/{len(relation_list)}) relation '{relation}'")
            initial_question = self.llm_initial_question(relation)
            initial_questions = [initial_question]

            def make_clarification_fn(rel: str, initial_q: str) -> Callable[[List[str]], str]:
                def clarification_fn(options: List[str]) -> str:
                    if rel == "@@start":
                        return self.llm_clarification_question(
                            "entity",
                            options,
                            initial_q,
                        )

                    return self.llm_clarification_question(
                        rel,
                        options,
                        initial_q,
                    )

                return clarification_fn

            question_bank[relation] = {
                "initial_questions": initial_questions,
                "clarification_fn": make_clarification_fn(relation, initial_question),
            }

        return question_bank

    def make_user_reply(self, option: str, relation: str) -> str:
        return self.generate_question_from_template(
            self.USER_REPLY_TEMPLATE,
            {
                "story": self.story_text,
                "rel": relation,
                "option": option,
            },
            label=f"User reply for option '{option}' ({relation})",
        )

    def make_final_answer(self, final_answers: List[List[str]], target_relation: str) -> str:
        values = [value for value, _ in final_answers]
        values_str = ", ".join(values)

        return self.generate_question_from_template(
            self.FINAL_ANSWER_TEMPLATE,
            {
                "story": self.story_text,
                "rel": target_relation,
                "values": values_str,
            },
            label=f"Final answer for relation '{target_relation}'",
        )

    @staticmethod
    def start_clarification_question(
        relation: str,
        options: List[str],
        question_bank: QuestionBank,
    ) -> str:
        return question_bank[relation]["clarification_fn"](options)

    def dfs_generate_dialogues(
        self,
        node: Dict[str, Any],
        story_id: str,
        target_relation: str,
        dialogue_so_far: List[DialogueTurn],
        question_bank: QuestionBank,
    ) -> List[DialogueRecord]:
        results: List[DialogueRecord] = []

        if node.get("ambiguous") is False:
            answer_text = self.make_final_answer(node["FinalAnswer"], target_relation)
            full_dialogue = dialogue_so_far + [{"speaker": "assistant", "text": answer_text}]
            results.append(
                {
                    "story_id": story_id,
                    "target_relation": target_relation,
                    "dialogue": full_dialogue,
                }
            )
            return results

        clarification_options = node["clarificationOptions"]
        options = [option for option, _ in clarification_options]
        relation = clarification_options[0][1]

        if relation == "@@start":
            clarification_question = self.start_clarification_question(
                target_relation,
                options,
                question_bank,
            )
        else:
            clarification_fn = question_bank[relation]["clarification_fn"]
            clarification_question = clarification_fn(options)

        dialogue_with_clarification = dialogue_so_far + [
            {"speaker": "assistant", "text": clarification_question}
        ]

        for option in options:
            user_reply = self.make_user_reply(option, relation)
            child_node = node["user"][option]
            results.extend(
                self.dfs_generate_dialogues(
                    child_node,
                    story_id,
                    target_relation,
                    dialogue_with_clarification + [{"speaker": "user", "text": user_reply}],
                    question_bank,
                )
            )

        return results

    def generate_dialogues_for_relation(
        self,
        story_id: str,
        target_relation: str,
        root_node: Dict[str, Any],
        question_bank: QuestionBank,
    ) -> List[DialogueRecord]:
        self._log(f"Generating dialogues for story '{story_id}', relation '{target_relation}'")
        initial_question = random.choice(question_bank[target_relation]["initial_questions"])
        base_dialogue = [{"speaker": "user", "text": initial_question}]
        dialogues = self.dfs_generate_dialogues(
            root_node,
            story_id,
            target_relation,
            base_dialogue,
            question_bank,
        )
        self._log(
            f"Completed relation '{target_relation}' with {len(dialogues)} dialogue branches"
        )
        return dialogues

    def generate_full_dataset(
        self,
        ambiguity_tree: Dict[str, Dict[str, Any]],
        question_bank: QuestionBank,
    ) -> List[DialogueRecord]:
        all_dialogues: List[DialogueRecord] = []

        for story_id, relations in ambiguity_tree.items():
            for target_relation, root_node in relations.items():
                dialogs = self.generate_dialogues_for_relation(
                    story_id,
                    target_relation,
                    root_node,
                    question_bank,
                )
                all_dialogues.extend(dialogs)

        return all_dialogues

    @staticmethod
    def show_conversation(example: DialogueRecord) -> None:
        print(f"Story ID        : {example['story_id']}")
        print(f"Target relation : {example['target_relation']}")
        print("=" * 60)

        for turn in example["dialogue"]:
            speaker = "\U0001f464 User" if turn["speaker"] == "user" else "\U0001f916 Assistant"
            print(f"{speaker}: {turn['text']}")

        print("=" * 60)

    @classmethod
    def show_story_conversations(cls, dataset: List[DialogueRecord], story_id: str) -> None:
        examples = [entry for entry in dataset if entry["story_id"] == story_id]
        print(f"Total conversations for story {story_id}: {len(examples)}\n")

        for index, example in enumerate(examples, start=1):
            print(f"\nConversation {index}")
            cls.show_conversation(example)

    @staticmethod
    def generate_ordered_tree(
        clean_tree: Dict[str, Dict[str, Any]],
        dialogues: List[DialogueRecord],
    ) -> Dict[str, Any]:
        def sanitize_structure(node: Any) -> None:
            if isinstance(node, dict):
                if "currentPath" in node:
                    del node["currentPath"]
                if "clarificationOptions" in node:
                    node["clarification_options"] = node["clarificationOptions"]
                    del node["clarificationOptions"]
                for value in node.values():
                    sanitize_structure(value)
            elif isinstance(node, list):
                for item in node:
                    sanitize_structure(item)

        def get_all_matching_dialogues(
            dialogue_list: List[DialogueRecord],
            choice_sequence: List[str],
        ) -> List[DialogueRecord]:
            matches: List[DialogueRecord] = []
            for dialogue in dialogue_list:
                match = True
                for index, choice_key in enumerate(choice_sequence):
                    user_turn_index = 2 + (index * 2)
                    if user_turn_index >= len(dialogue["dialogue"]):
                        match = False
                        break
                    if choice_key not in dialogue["dialogue"][user_turn_index]["text"]:
                        match = False
                        break
                if match:
                    matches.append(dialogue)
            return matches

        def enrich_node(
            node: Dict[str, Any],
            current_dialogues: List[DialogueRecord],
            choice_history: List[str],
            turn_index: int,
        ) -> None:
            if turn_index == 1 and current_dialogues:
                node["initial_question"] = current_dialogues[0]["dialogue"][0]["text"]
                node["clarification_question"] = current_dialogues[0]["dialogue"][1]["text"]

            if "user" in node:
                for option_key, child_node in node["user"].items():
                    new_history = choice_history + [option_key]
                    matching_dialogues = get_all_matching_dialogues(current_dialogues, new_history)
                    matching_dialogue = matching_dialogues[0] if matching_dialogues else None

                    if matching_dialogue:
                        child_node["user_reply"] = matching_dialogue["dialogue"][turn_index + 1]["text"]

                        if child_node.get("ambiguous"):
                            child_node["clarification_question"] = matching_dialogue["dialogue"][turn_index + 2]["text"]
                            enrich_node(child_node, matching_dialogues, new_history, turn_index + 2)
                        else:
                            child_node["final_answer_text"] = matching_dialogue["dialogue"][turn_index + 2]["text"]

        def reorder_node(node: Dict[str, Any]) -> Dict[str, Any]:
            ordered_node: Dict[str, Any] = {}

            if "user_reply" in node:
                ordered_node["user_reply"] = node["user_reply"]
            if "ambiguous" in node:
                ordered_node["ambiguous"] = node["ambiguous"]
            if "initial_question" in node:
                ordered_node["initial_question"] = node["initial_question"]
            if "clarification_options" in node:
                ordered_node["clarification_options"] = node["clarification_options"]
            if "clarification_question" in node:
                ordered_node["clarification_question"] = node["clarification_question"]
            if "user" in node:
                ordered_node["user"] = {}
                for key, value in node["user"].items():
                    ordered_node["user"][key] = reorder_node(value)
            if "final_answer_text" in node:
                ordered_node["final_answer_text"] = node["final_answer_text"]
            if "FinalAnswer" in node:
                ordered_node["FinalAnswer"] = node["FinalAnswer"]

            return ordered_node

        final_tree: Dict[str, Any] = {}

        for story_id, relations in clean_tree.items():
            final_tree[story_id] = {}
            for relation_name, relation_data in relations.items():
                current_node = deepcopy(relation_data)
                sanitize_structure(current_node)

                relevant_dialogues = [
                    dialogue
                    for dialogue in dialogues
                    if dialogue["story_id"] == story_id and dialogue["target_relation"] == relation_name
                ]
                if relevant_dialogues:
                    enrich_node(current_node, relevant_dialogues, [], 1)

                final_tree[story_id][relation_name] = reorder_node(current_node)

        return final_tree


def extract_relations(graph: Graph) -> List[str]:
    relations = set()
    for _, edges in graph.items():
        for _, relation in edges:
            relations.add(relation)
    return sorted(relations)


def normalize_story_graph(graph_data: Dict[str, Any], story_id: str) -> Graph:
    if story_id in graph_data and isinstance(graph_data[story_id], dict):
        return graph_data[story_id]
    return graph_data


def normalize_story_ambiguity_tree(
    ambiguity_data: Dict[str, Any],
    story_id: str,
) -> Dict[str, Dict[str, Any]]:
    if story_id in ambiguity_data and isinstance(ambiguity_data[story_id], dict):
        return {story_id: ambiguity_data[story_id]}
    return {story_id: ambiguity_data}


def save_dialogues_jsonl(dialogues: List[DialogueRecord], output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8") as file_obj:
        for dialogue in dialogues:
            file_obj.write(json.dumps(dialogue, ensure_ascii=False) + "\n")


def save_dialogues_json(dialogues: List[DialogueRecord], output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8") as file_obj:
        json.dump(dialogues, file_obj, indent=4, ensure_ascii=False)


def save_ordered_tree_json(ordered_tree: Dict[str, Any], output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8") as file_obj:
        json.dump(ordered_tree, file_obj, indent=4, ensure_ascii=False)


def show_conversation(example: DialogueRecord) -> None:
    print(f"Story ID        : {example['story_id']}")
    print(f"Target relation : {example['target_relation']}")
    print("=" * 60)

    for turn in example["dialogue"]:
        speaker = "\U0001f464 User" if turn["speaker"] == "user" else "\U0001f916 Assistant"
        print(f"{speaker}: {turn['text']}")

    print("=" * 60)


def show_story_conversations(
    story_id: str,
    dataset: Optional[List[DialogueRecord]] = None,
) -> None:
    examples_source = DATASET if dataset is None else dataset
    examples = [entry for entry in examples_source if entry["story_id"] == story_id]

    print(f"Total conversations for story {story_id}: {len(examples)}\n")

    for index, example in enumerate(examples, start=1):
        print(f"\nConversation {index}")
        show_conversation(example)


def run_story_pipeline(
    story_id: str,
    ambiguity_tree: Dict[str, Any],
    graph: Dict[str, Any],
    story_text: str,
    gemini_api_key: Optional[str] = None,
    model_name: str = DEFAULT_GEMINI_FLASH_MODEL,
    groq_api_keys: Optional[List[str]] = None,
    groq_model_candidates: Optional[List[str]] = None,
    random_seed: Optional[int] = None,
    dotenv_path: Optional[str] = None,
    verbose: bool = True,
    llm_client: Optional[Any] = None,
) -> Dict[str, Any]:
    def log(message: str) -> None:
        if verbose:
            print(message, flush=True)

    if random_seed is not None:
        random.seed(random_seed)
        log(f"Random seed set to {random_seed}")

    log(f"Preparing pipeline for story '{story_id}'")
    story_graph = normalize_story_graph(graph, story_id)
    story_ambiguity_tree = normalize_story_ambiguity_tree(ambiguity_tree, story_id)
    relations = extract_relations(story_graph)
    log(f"Extracted {len(relations)} relations from graph")

    helper = GeminiStoryHelper(
        story_text=story_text,
        gemini_api_key=gemini_api_key,
        model_name=model_name,
        groq_api_keys=groq_api_keys,
        groq_model_candidates=groq_model_candidates,
        dotenv_path=dotenv_path,
        verbose=verbose,
        llm_client=llm_client,
    )
    log("Starting question bank generation")
    question_bank = helper.build_question_bank_llm(relations)
    log("Question bank ready; generating dialogues")
    all_dialogues = helper.generate_full_dataset(story_ambiguity_tree, question_bank)
    log(f"Generated {len(all_dialogues)} dialogues; building ordered tree")
    ordered_tree = helper.generate_ordered_tree(story_ambiguity_tree, all_dialogues)
    log("Ordered tree generation complete")

    return {
        "story_id": story_id,
        "relations": relations,
        "dialogues": all_dialogues,
        "ordered_tree": ordered_tree,
    }
