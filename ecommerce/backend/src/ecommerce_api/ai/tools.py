"""The four assistant capabilities. Business scope is checked before any side effect."""

from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy.orm import Session

from ecommerce_api.commerce.service import get_order_detail
from ecommerce_api.knowledge.service import search_documents
from ecommerce_api.support_client import SupportClient


class AssistantTools:
    def __init__(
        self, session: Session, support: SupportClient, conversation: dict, message_id: str
    ):
        self.session = session
        self.support = support
        self.conversation = conversation
        self.message_id = message_id
        self.steps: list[dict] = []

    @property
    def customer_id(self) -> str:
        return str(self.conversation["customer_id"])

    def operation_key(self, action: str) -> str:
        return str(uuid5(NAMESPACE_URL, f"support-ai:{self.message_id}:{action}"))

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
        return facts

    def fetch_documents(self, query: str, topic: str | None) -> list[dict]:
        passages = search_documents(self.session, query, topic=topic, limit=3)
        self.steps.append(
            {
                "tool": "fetch_documents",
                "query": query,
                "topic": topic,
                "source_ids": [str(row["chunk_id"]) for row in passages],
            }
        )
        return passages

    def current_ticket(self) -> dict | None:
        """Refresh case state as backend context, not a fifth model-facing capability."""
        ticket_id = self.conversation.get("ticket_id")
        if ticket_id is None:
            return None
        return self.support.request(
            "GET", f"/api/v1/customers/{self.customer_id}/tickets/{ticket_id}"
        )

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
            "description": description,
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

    def connect_to_human(
        self, reason: str, summary: str, completed_checks: list[dict] | None = None
    ) -> dict:
        self.conversation = self.support.handoff(
            {
                "customer_id": self.customer_id,
                "conversation_id": str(self.conversation["id"]),
                "reason": reason,
                "summary": summary,
                "completed_checks": completed_checks or [],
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
