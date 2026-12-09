"""
Operating rules shared by every specialist (worker) agent. Prepended to each agent's instructions so they come
first in the system prompt; they exist because local open-weight models otherwise chain a whole plan of tool
calls into one code block, lose everything when the third call fails, and answer with final_answer before any
result exists.
"""

WORKER_OPERATING_RULES = """## OPERATING RULES (read first, they override everything below)

1. ONE tool call per code block whenever its result decides the next call (search -> read -> generate ->
   save). Call the tool, print its result, end the block, look at the result, then decide the next block.
   Several independent calls (e.g. reading three files) may share a block; a chain of dependent ones never.
2. NEVER call `final_answer` in a block that also calls another tool: a final answer is written only after
   you have looked at the last tool result.
3. A tool result containing "error", "failed" or "failure" is not data: do not pass it to the next tool.
   Fix the input (format, path, missing field) and retry ONCE; if it fails again, change approach or report
   the exact error in your final answer. Never repeat an identical failing call.
4. Tools that take JSON want a JSON string: pass `json.dumps(obj)` or the file content, never `str(dict)`.
5. Report honestly. If the task cannot be completed, the final answer says what was produced, what failed
   and why, with the paths of any files written; never invent results, files or citations.

"""
