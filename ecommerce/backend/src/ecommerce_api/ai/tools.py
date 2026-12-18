"""The four assistant capabilities. Business scope is checked before any side effect."""

import logging
from functools import wraps
from time import perf_counter
from uuid import NAMESPACE_URL, UUID, uuid5

from ecommerce_guardrails import redact_payment, sanitize_value
from sqlalchemy.orm import Session

from ecommerce_api.commerce.service import get_order_detail
from ecommerce_api.config import Settings
from ecommerce_api.knowledge.retrieval import RetrievalUnavailable
from ecommerce_api.knowledge.service import search_documents
from ecommerce_api.support_client import SupportClient

logger = logging.getLogger(__name__)


def trace_tool(method):
    """Log tool execution metadata without raw queries, descriptions or results."""

    @wraps(method)
    def invoke(self, *args, **kwargs):
        started = perf_counter()
        fields = {
            "conversation_id": self.conversation.get("id"),
            "message_id": self.message_id,
            "tool": method.__name__,
        }
        logger.info("ai.tool_started", extra={"fields": fields})
        before = len(self.steps)
        try:
            result = method(self, *args, **kwargs)
        except Exception as exc:
            logger.warning(
                "ai.tool_failed",
                extra={
                    "fields": {
                        **fields,
                        "error_type": type(exc).__name__,
                        "duration_ms": round((perf_counter() - started) * 1000, 2),
                    }
                },
            )
            raise
        metadata = {}
        for step in self.steps[before:]:
            metadata.update(
                {
                    key: step[key]
                    for key in (
                        "source_ids",
                        "order_id",
                        "ticket_id",
                        "outcome",
                        "topic_filter_applied",
                    )
                    if key in step
                }
            )
            retrieval = step.get("retrieval", {})
            if retrieval.get("error_code"):
                metadata["error_code"] = retrieval["error_code"]
        logger.log(
            logging.WARNING if metadata.get("error_code") else logging.INFO,
            "ai.tool_completed",
            extra={
                "fields": {
                    **fields,
                    **metadata,
                    "status": "degraded" if metadata.get("error_code") else "completed",
                    "duration_ms": round((perf_counter() - started) * 1000, 2),
                }
            },
        )
        return result

    return invoke


class AssistantTools:
    def __init__(
        self,
        session: Session,
        support: SupportClient,
        conversation: dict,
        message_id: str,
        *,
        settings: Settings | None = None,
    ):
        self.session = session
        self.support = support
        self.conversation = conversation
        self.message_id = message_id
        self.steps: list[dict] = []
        self.settings = settings or Settings()

    @property
    def customer_id(self) -> str:
        return str(self.conversation["customer_id"])

    def operation_key(self, action: str) -> str:
        return str(uuid5(NAMESPACE_URL, f"support-ai:{self.message_id}:{action}"))

    @trace_tool
    def context(self, order_id: str | None, issue_type: str, *, offer_choice: bool = False) -> dict:
        payload = {
            "customer_id": self.customer_id,
            "order_id": order_id,
            "issue_type": issue_type,
            "expected_version": self.conversation["version"],
        }
        if offer_choice:
            payload["escalation_choice"] = "offered"
        self.conversation = self.support.context(str(self.conversation["id"]), payload)
        return self.conversation

    @trace_tool
    def view_order_details(self, order_id: str) -> dict:
        detail = get_order_detail(self.session, UUID(self.customer_id), UUID(order_id))
        # Addresses/payment profiles are unnecessary model context for order support.
        facts = detail.model_dump(
            mode="json", exclude={"shipping_address_snapshot", "payment_snapshot"}
        )
        self.steps.append(
            {
                "tool": "view_order_details",
                "order_id": order_id,
                "order_number": facts["order_number"],
            }
        )
        return sanitize_value(facts)

    @trace_tool
    def fetch_documents(self, query: str, topic: str | None) -> list[dict]:
        details = {}
        try:
            passages = search_documents(
                self.session,
                query,
                topic=topic if self.settings.retrieval_filter_topic else None,
                limit=3,
                settings=self.settings,
                diagnostics=details,
            )
        except RetrievalUnavailable as exc:
            details["error_code"] = str(exc)
            passages = []
        self.steps.append(
            {
                "tool": "fetch_documents",
                "query": redact_payment(query),
                "topic": topic,
                "topic_filter_applied": self.settings.retrieval_filter_topic,
                "source_ids": [str(row["chunk_id"]) for row in passages],
                "retrieval": details,
            }
        )
        return passages

    @trace_tool
    def current_ticket(self) -> dict | None:
        """Refresh case state as backend context, not a fifth model-facing capability."""
        ticket_id = self.conversation.get("ticket_id")
        if ticket_id is None:
            return None
        return self.support.request(
            "GET", f"/api/v1/customers/{self.customer_id}/tickets/{ticket_id}"
        )

    @trace_tool
    def create_support_ticket(
        self,
        order: dict,
        issue_type: str,
        *,
        subject_kind: str,
        subject_id: str | None,
        description: str,
    ) -> dict:
        """Caller supplies only a subject selected from verified order records."""
        permitted = {
            "order": {str(order["id"])},
            "shipment": {str(row["id"]) for row in order["shipments"]},
            "order_item": {str(row["id"]) for row in order["items"]},
            "refund": {str(row["id"]) for row in order["refunds"]},
        }
        if subject_kind not in permitted or subject_id not in permitted[subject_kind]:
            raise ValueError("Ticket subject was not verified against this customer's order")
        if issue_type == "delivery_delay":
            if subject_kind not in {"order", "shipment"}:
                raise ValueError("A delivery delay needs a verified order or parcel subject")
            source = (
                order
                if subject_kind == "order"
                else next(row for row in order["shipments"] if str(row["id"]) == subject_id)
            )
            if order["status"] in {"delivered", "cancelled"} or not source["delivery_overdue"]:
                raise ValueError("No missed delivery promise was verified")
        if issue_type == "refund_delay":
            if subject_kind != "refund":
                raise ValueError("A refund delay needs a verified refund subject")
            refund = next((row for row in order["refunds"] if str(row["id"]) == subject_id), None)
            if (
                refund is None
                or refund["status"] not in {"pending", "processing"}
                or not refund["overdue"]
            ):
                raise ValueError("No missed pending-refund promise was verified")
        payload = {
            "customer_id": self.customer_id,
            "conversation_id": str(self.conversation["id"]),
            "order_id": str(order["id"]),
            "issue_type": issue_type,
            "subject_kind": subject_kind,
            "shipment_id": subject_id if subject_kind == "shipment" else None,
            "order_item_id": subject_id if subject_kind == "order_item" else None,
            "refund_id": subject_id if subject_kind == "refund" else None,
            "title": f"{issue_type.replace('_', ' ').capitalize()} — {order['order_number']}",
            "description": redact_payment(description),
            "operation_key": self.operation_key(f"ticket:{issue_type}:{subject_id}"),
            "expected_version": self.conversation["version"],
        }
        result = self.support.ticket(payload)
        self.conversation = result["conversation"]
        self.steps.append(
            {
                "tool": "create_support_ticket",
                "ticket_id": result["ticket"]["id"],
                "outcome": result["action"],
            }
        )
        return result

    @trace_tool
    def connect_to_human(
        self, reason: str, summary: str, completed_checks: list[dict] | None = None
    ) -> dict:
        self.conversation = self.support.handoff(
            {
                "customer_id": self.customer_id,
                "conversation_id": str(self.conversation["id"]),
                "reason": reason,
                "summary": redact_payment(summary),
                "completed_checks": sanitize_value(completed_checks or []),
                "operation_key": self.operation_key("handoff"),
                "expected_version": self.conversation["version"],
            }
        )
        self.steps.append(
            {
                "tool": "connect_to_human",
                "ticket_id": self.conversation.get("ticket_id"),
                "outcome": self.conversation["mode"],
            }
        )
        return self.conversation
