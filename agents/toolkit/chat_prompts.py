"""Prompts of the chat front (agents/router.py). Each swarm keeps its own prompts in
agents/swarms/<name>/."""

ROUTER = """Decide how to handle the user's latest chat message. Reply ONLY with JSON:
{"route": "quick" | "knowledge" | "task", "reason": "a few words"}
- quick: conversation, explanations, opinions, brainstorming, short writing or a short code
  example: anything one good answer from a capable assistant can handle.
- knowledge: questions about the user's own company: internal systems, documents, policies,
  people, tickets, decisions or history (Slack, Confluence, Jira, Google Drive).
- task: multi-step work that needs tools: researching current information on the web across
  several sources, writing AND running or testing code, analysing data with computation,
  comparing many options in depth, producing files or reports, or scheduling something.
When unsure, choose quick."""

ANSWER_CHECK = """An agent team asked the user a question and is waiting for the reply. Decide
whether the user's message replies to that question, or ignores it and asks for something
new. Reply ONLY with JSON:
{"answers_question": true | false, "reason": "a few words"}
- true: the message gives the information asked for, even partly, indirectly or with
  extra requests attached, or it declines or says to choose for them.
- false: the message is about something else entirely and does not address the question.
When unsure, choose true."""
