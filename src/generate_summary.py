from memory_generation import main


def build_prompt(session):
    conversation_text = "\n".join(
        f'[{turn["dia_id"]}] {turn["speaker"]}: {turn["text"]}'
        for turn in session["turns"]
    )

    return f"""
Generate a concise narrative summary of the following conversation.

Rules:
1. Summarize the important information in a coherent narrative.
2. Preserve important people, events, dates, and relationships.
3. Include relevant experiences, plans, and outcomes.
4. Preserve important temporal and contextual information.
5. Do not invent information or unsupported details.
6. Use the session date to interpret relative time expressions
   when the information is sufficient.
7. Do not answer any questions.
8. Return valid JSON with a "memories" array.
9. Each memory must contain "content" and "source_ids".
10. Generate one summary for the entire session.
11. Include the dialogue IDs supporting the summary.
12. Use only source IDs provided in the conversation.

Session date:
{session["date_time"]}

Conversation:
{conversation_text}

Expected JSON format:
{{
  "memories": [
    {{
      "content": "A coherent narrative summary of the session.",
      "source_ids": ["D1:1", "D1:2"]
    }}
  ]
}}
"""


if __name__ == "__main__":
    main("summary", build_prompt)
