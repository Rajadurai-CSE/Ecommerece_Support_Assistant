"""One request-owned AI turn with retry-safe publication and durable execution traces."""

import logging
from datetime import UTC, datetime
from time import perf_counter
from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy import select
from sqlalchemy.orm import Session

from ecommerce_api.ai.checkpoints import checkpoint_store
from ecommerce_api.ai.model import ChatModel, ModelUnavailable
from ecommerce_api.ai.models import AiRun
from ecommerce_api.ai.tools import AssistantTools
from ecommerce_api.ai.workflow import AssistantWorkflow
from ecommerce_api.config import Settings
from ecommerce_api.support_client import SupportClient, SupportError

logger = logging.getLogger(__name__)


def process_turn(
    session: Session,
    support: SupportClient,
    settings: Settings,
    conversation: dict,
    message: dict,
    *,
    model: ChatModel | None = None,
) -> dict:
    """Caller owns the per-conversation database lock and commits this run's transaction."""
    previous = session.scalar(select(AiRun).where(AiRun.input_message_id == UUID(message["id"])))
    if previous is not None:
        return support.conversation(str(conversation["customer_id"]), str(conversation["id"]))
    started = perf_counter()
    log_fields = {"conversation_id": str(conversation["id"]), "message_id": str(message["id"])}
    logger.info("ai.turn_started", extra={"fields": log_fields})
    chat_model = model or ChatModel(settings)
    tools = AssistantTools(session, support, conversation, message["id"])
    run = AiRun(
        conversation_id=UUID(conversation["id"]),
        input_message_id=UUID(message["id"]),
        expected_conversation_version=conversation["version"],
        provider="google",
        model_id=settings.llm_model,
        status="running",
        started_at=datetime.now(UTC),
        tool_steps=[],
    )
    session.add(run)
    session.flush()
    try:
        workflow = AssistantWorkflow(tools, chat_model)
        history = [
            {"role": row["sender_type"], "content": row["content"]}
            for row in conversation["messages"]
        ]
        with checkpoint_store(settings) as store:
            graph = workflow.graph(store)
            config = {
                "configurable": {"thread_id": str(conversation["id"])},
                "recursion_limit": 8,
            }
            system_id = next(
                (
                    row["id"]
                    for row in reversed(conversation["messages"])
                    if row["sender_type"] == "system"
                ),
                None,
            )
            turn = {
                "text": message["content"],
                "history": history,
                "plan": {},
                "order": None,
                "passages": [],
                "answer": None,
                "citations": [],
                "handed_off": False,
                "tool_steps": [],
                "last_system_message_id": system_id,
            }
            # Human/closed lifecycle updates invalidate unfinished troubleshooting checks.
            previous_state = graph.get_state(config).values
            if previous_state.get("last_system_message_id") != system_id:
                turn.update(pending_check=None, pending_item_name=None)
            result = graph.invoke(turn, config=config)
        if not result.get("handed_off"):
            answer = result.get("answer") or "I don't know based on the available information."
            tools.conversation = support.assistant(
                str(conversation["id"]),
                {
                    "customer_id": tools.customer_id,
                    "content": answer,
                    "citations": result.get("citations", []),
                    "client_message_id": str(
                        uuid5(NAMESPACE_URL, f"assistant-reply:{message['id']}")
                    ),
                    "expected_version": tools.conversation["version"],
                },
            )
        run.status = "completed"
    except ModelUnavailable as exc:
        logger.warning(
            "ai.model_fallback",
            extra={
                "fields": {
                    **log_fields,
                    "error_code": exc.code,
                }
            },
        )
        run.status = "failed"
        run.error_code = exc.code
        try:
            current = support.conversation(tools.customer_id, str(conversation["id"]))
            tools.conversation = current
            if current["mode"] == "ai":
                tools.context(
                    current.get("order_id"), current.get("issue_type") or "other", offer_choice=True
                )
                message_text = (
                    "The AI service's usage limit has been reached. Your message is saved. "
                    "You can try again later or connect to human support."
                    if exc.code == "model_rate_limited"
                    else "I couldn't reach the AI service to verify an answer right now. "
                    "Your message is saved. You can try again or connect to human support."
                )
                tools.conversation = support.assistant(
                    str(conversation["id"]),
                    {
                        "customer_id": tools.customer_id,
                        "content": message_text,
                        "citations": [],
                        "client_message_id": str(
                            uuid5(NAMESPACE_URL, f"assistant-reply:{message['id']}")
                        ),
                        "expected_version": tools.conversation["version"],
                    },
                )
            else:
                run.status = "superseded"
                run.error_code = "conversation_changed"
        except SupportError as recovery_error:
            if recovery_error.status_code != 409:
                raise
            run.status = "superseded"
            run.error_code = "conversation_changed"
            tools.conversation = support.conversation(tools.customer_id, str(conversation["id"]))
    except SupportError as exc:
        if exc.status_code != 409:
            raise
        # Assignment/customer state changed while the model ran: publish no late AI reply.
        run.status = "superseded"
        run.error_code = "conversation_changed"
        tools.conversation = support.conversation(tools.customer_id, str(conversation["id"]))
    run.tool_steps = tools.steps
    run.finished_at = datetime.now(UTC)
    run.input_tokens = chat_model.usage["input_tokens"]
    run.output_tokens = chat_model.usage["output_tokens"]
    assistant_messages = [
        row
        for row in tools.conversation.get("messages", [])
        if row["sender_type"] == "assistant" and row["sequence"] > message["sequence"]
    ]
    if assistant_messages and run.status in {"completed", "failed"}:
        run.output_message_id = UUID(assistant_messages[-1]["id"])
    session.flush()
    logger.info(
        "ai.turn_completed",
        extra={
            "fields": {
                **log_fields,
                "run_id": str(run.id),
                "status": run.status,
                "error_code": run.error_code,
                "tools": [step.get("tool") for step in tools.steps],
                "input_tokens": run.input_tokens,
                "output_tokens": run.output_tokens,
                "duration_ms": round((perf_counter() - started) * 1000, 2),
            }
        },
    )
    return tools.conversation
