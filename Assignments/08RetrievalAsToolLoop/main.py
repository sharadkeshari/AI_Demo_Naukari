"""Retrieval as a Tool Loop.

A policy assistant may search a supplied local handbook when its model requests
evidence. Complete only search_handbook, execute_search_call, and
run_retrieval_loop.

The deterministic retriever, message/result types, tool schema, Groq-compatible
model client, and limits are supplied. Pytest injects a mocked model and local
retriever, so no API key or network access is required.

Required behavior:
- search_handbook passes the exact query to HANDBOOK_RETRIEVER, preserves result
  order and chunk IDs, and truncates each content field to CONTENT_LIMIT.
- execute_search_call accepts only a search_handbook call with a nonblank string
  query. It always preserves the call ID. Invalid calls return the documented
  error ToolResultMessage without searching.
- run_retrieval_loop validates max_steps as a positive non-boolean integer,
  starts with one UserMessage, calls model.complete(messages, tools), appends
  assistant messages and tool results in order, and supports later refined
  searches.
- A nonblank assistant response without tool calls terminates successfully.
- The evidence trace preserves search order, queries, and retrieved chunk IDs.
- Reaching max_steps returns LIMIT_REACHED instead of looping forever.

Not required: building an index, web search, real model calls during evaluation,
prompt grading, answer-style grading, a UI, or deployment.
"""

from __future__ import annotations

from utils.handbook import CONTENT_LIMIT, HANDBOOK_RETRIEVER
from utils.models import (
    AssistantMessage,
    EvidenceTrace,
    EvidenceChunk,
    InvalidStepLimitError,
    RetrievalRunResult,
    RunStatus,
    SearchEvidence,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from utils.tool_schema import SEARCH_TOOL_SCHEMA


def search_handbook(query: str) -> SearchEvidence:
    # TODO 1: Send the exact query to HANDBOOK_RETRIEVER. Preserve returned
    # order and chunk IDs, and truncate each content value to CONTENT_LIMIT.
    documents = HANDBOOK_RETRIEVER.invoke(query)

    chunks = tuple(
      EvidenceChunk(
          chunk_id=document.chunk_id,
          content = document.content[:CONTENT_LIMIT]
      )  
      for document in documents
    )
    return SearchEvidence(query=query, chunks=chunks)


def execute_search_call(tool_call: ToolCall) -> ToolResultMessage:
    # TODO 2: Accept only tool name "search_handbook" with a nonblank string
    # `query`. Always copy the request call ID into the ToolResultMessage.
    # Return the documented error result, without searching, for invalid calls.
    name = tool_call.name
    arguments = tool_call.arguments
    query = arguments.get('query')
    if name == "search_handbook" and (len(arguments)==1 and isinstance(query, str)) and query.strip():
        evidence = search_handbook(query)
        return ToolResultMessage(tool_call_id=tool_call.id, name=name, evidence=evidence, error=None)
    else:
        return ToolResultMessage(tool_call_id=tool_call.id,name= tool_call.name, evidence= None, error="invalid_search_call")


def run_retrieval_loop(model, user_message: str, max_steps: int) -> RetrievalRunResult:
    # TODO 3: Validate max_steps as a positive non-boolean integer. Maintain an
    # ordered UserMessage -> AssistantMessage -> ToolResultMessage loop, permit
    # refined searches, accumulate EvidenceTrace records, return success for a
    # nonblank final answer, and return LIMIT_REACHED at the hard step bound.
    
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps <= 0:
        raise InvalidStepLimitError("max_steps must be a positive non-boolean integer")

    messages=[UserMessage(user_message)]
    evidence_traces=[]
    for step in range(max_steps):
        assistant_message: AssistantMessage  = model.complete(messages.copy(), SEARCH_TOOL_SCHEMA)
        #assistant_message = AssistantMessage(assistant_message)
        messages.append(assistant_message)
        if assistant_message.tool_calls:
            for tool_call in assistant_message.tool_calls:
                tool_result: ToolResultMessage = execute_search_call(tool_call)
                messages.append(tool_result)
                if tool_result.evidence is not None:
                    evidence_traces.append(
                        EvidenceTrace(
                            query=tool_result.evidence.query,
                            chunk_ids=tuple(
                                chunk.chunk_id
                                for chunk in tool_result.evidence.chunks
                            )
                        )
                    )
            continue
        if assistant_message.content and assistant_message.content.strip():
            return RetrievalRunResult(RunStatus.COMPLETED, assistant_message.content,tuple(evidence_traces),tuple(messages),step+1)

    return RetrievalRunResult(RunStatus.LIMIT_REACHED, None, tuple(evidence_traces), tuple(messages),max_steps)
