from memory_generation import main


def build_prompt(session):
    conversation_text = "\n".join(
        f'[{turn["dia_id"]}] {turn["speaker"]}: {turn["text"]}'
        for turn in session["turns"]
    )

    return f"""
Extract atomic facts from the following conversation.

Rules:
1. Extract explicit, independently verifiable facts.
2. Each memory must express one independent fact.
3. Preserve names, events, dates, and important details.
4. Convert relative dates to absolute dates when the
   session date provides enough information.
5. Do not infer relationships or events that are not
   supported by the conversation.
6. Preserve distinct facts instead of merging them
   into overly broad statements.
7. Include the dialogue IDs that support each fact.
8. Use only source IDs provided in the conversation.
9. Do not answer any questions.
10. Return valid JSON with a "memories" array.
11. Each memory must contain "content" and "source_ids".

Session date:
{session["date_time"]}

Conversation:
{conversation_text}

Expected JSON format:
{{
  "memories": [
    {{
      "content": "A factual statement.",
      "source_ids": ["D1:1"]
    }}
  ]
}}
"""


if __name__ == "__main__":
    main("atomic", build_prompt)
