from memory_generation import main


def build_prompt(session):
    conversation_text = "\n".join(
        f'[{turn["dia_id"]}] {turn["speaker"]}: {turn["text"]}'
        for turn in session["turns"]
    )

    return f"""
Extract event-based memories from the following conversation.

Rules:
1. Organize information around distinct events or experiences.
2. Each memory must describe one coherent event.
3. Include relevant people, actions, dates, and outcomes.
4. Preserve important temporal and contextual relationships.
5. Do not invent events or unsupported details.
6. Use the session date to interpret relative time expressions
   when the information is sufficient.
7. Include the dialogue IDs supporting each event.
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
      "content": "A coherent event description.",
      "source_ids": ["D1:1"]
    }}
  ]
}}
"""


if __name__ == "__main__":
    main("event", build_prompt)
