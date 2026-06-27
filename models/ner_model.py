import re

ner_pipeline = None


def _format_entities(entities):
    if not entities:
        return "No named entities found."

    lines = []
    for entity in entities:
        lines.append(
            f"{entity['text']} - {entity['label']} "
            f"(score: {entity['score']:.2f})"
        )

    return "\n".join(lines)


def _fallback_ner(text):
    matches = re.finditer(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text)
    entities = []

    for match in matches:
        value = match.group(0)
        if value.lower() in {"the", "this", "that", "a", "an"}:
            continue

        entities.append({
            "text": value,
            "label": "NAME/PLACE",
            "score": 0.50
        })

    return _format_entities(entities)


def run_ner(text):
    global ner_pipeline

    if ner_pipeline is None:
        try:
            from transformers import pipeline

            ner_pipeline = pipeline(
                "ner",
                model="dslim/bert-base-NER",
                aggregation_strategy="simple",
                local_files_only=True
            )
        except Exception:
            return _fallback_ner(text)

    results = ner_pipeline(text)
    entities = [
        {
            "text": item.get("word", "").strip(),
            "label": item.get("entity_group", "ENTITY"),
            "score": float(item.get("score", 0))
        }
        for item in results
    ]

    return _format_entities(entities)
