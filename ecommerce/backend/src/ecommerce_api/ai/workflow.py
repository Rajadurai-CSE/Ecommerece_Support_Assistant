"""Model-directed replies or tool plans, with verified evidence and support rules."""

import re
from datetime import UTC, datetime
from typing import TypedDict
from uuid import UUID

from fastapi import HTTPException
from langgraph.graph import END, START, StateGraph
from sqlalchemy import select

from ecommerce_api.ai.model import Analysis, ChatModel
from ecommerce_api.ai.tools import AssistantTools
from ecommerce_api.commerce.models import Order


class WorkflowState(TypedDict, total=False):
    text: str
    history: list[dict]
    plan: dict
    order: dict | None
    passages: list[dict]
    answer: str | None
    citations: list[dict]
    pending_check: str | None
    pending_item_name: str | None
    last_system_message_id: str | None
    handed_off: bool
    tool_steps: list[dict]


ORDER_ISSUES = {
    "order_status",
    "delivery_delay",
    "refund_delay",
    "delivered_not_received",
    "missing_item",
}
UNKNOWN = (
    "I don't know based on the available order records and policy documents. "
    "I can connect you to human support if you would like."
)


class AssistantWorkflow:
    def __init__(self, tools: AssistantTools, model: ChatModel):
        self.tools = tools
        self.model = model

    def analyze(self, state: WorkflowState) -> dict:
        plan = self.model.analyze(
            state["text"],
            state["history"],
            {
                "issue_type": self.tools.conversation.get("issue_type"),
                "order_selected": bool(self.tools.conversation.get("order_id")),
                "ticket_linked": bool(self.tools.conversation.get("ticket_id")),
                "escalation_choice": self.tools.conversation.get("escalation_choice"),
                "pending_check": state.get("pending_check"),
                "pending_item_name": state.get("pending_item_name"),
            },
        )
        if plan.route == "conversation":
            return {
                "plan": plan.model_dump(),
                "answer": plan.direct_response,
                "citations": [],
                "tool_steps": [],
            }
        if plan.issue_type == "other" and (
            state.get("pending_check") or self.tools.conversation.get("ticket_id")
        ):
            plan.issue_type = self.tools.conversation.get("issue_type") or "other"
        if state.get("pending_check") in {"delivery_checks", "missing_item_checks"}:
            confirmation = re.sub(r"[^a-z ]", "", state["text"].lower()).strip()
            if confirmation in {"yes", "yes i have", "already checked", "i checked", "confirmed"}:
                plan.checks_confirmed = True
        if state.get("pending_check") == "missing_item_name" and not plan.item_name:
            plan.item_name = state["text"][:160]
        elif not plan.item_name and state.get("pending_item_name"):
            plan.item_name = state["pending_item_name"]
        return {"plan": plan.model_dump()}

    def gather(self, state: WorkflowState) -> dict:
        if state.get("answer"):
            return {}
        plan = Analysis.model_validate(state["plan"])
        update = {}
        if plan.issue_type in ORDER_ISSUES or "view_order_details" in plan.tools:
            selected = (
                str(self.tools.conversation["order_id"])
                if self.tools.conversation.get("order_id")
                else None
            )
            requested = plan.order_number
            orders = []
            if requested or selected is None:
                orders = self.tools.session.scalars(
                    select(Order)
                    .where(Order.customer_id == UUID(self.tools.customer_id))
                    .order_by(Order.placed_at.desc())
                ).all()
            if requested:
                matched = next(
                    (order for order in orders if order.order_number.lower() == requested.lower()),
                    None,
                )
                if matched is None:
                    return {
                        "answer": (
                            "I couldn't find that order for the selected customer. "
                            "Please choose one of your orders or check the order number."
                        )
                    }
                if selected and selected != str(matched.id):
                    return {
                        "answer": (
                            "This conversation is linked to a different order. "
                            "Please start a new chat from the order you want help with."
                        )
                    }
                selected = str(matched.id)
            if selected is None and len(orders) == 1:
                selected = str(orders[0].id)
            if selected is None:
                examples = ", ".join(order.order_number for order in orders[:6])
                return {
                    "answer": "Which order would you like help with? "
                    + (
                        f"Your recent orders include {examples}."
                        if examples
                        else "You don't have any orders yet."
                    )
                }
            try:
                update["order"] = self.tools.view_order_details(selected)
            except HTTPException:
                return {
                    "answer": (
                        "I couldn't retrieve that order for the selected customer. "
                        "Please check the order selection."
                    )
                }
        if "fetch_documents" in plan.tools or plan.issue_type == "policy_question":
            update["passages"] = self.tools.fetch_documents(
                plan.document_query or state["text"], plan.document_topic
            )
        return {**update, "tool_steps": self.tools.steps}

    def _offer(self, order_id: str | None, issue: str) -> None:
        self.tools.context(order_id, issue, offer_choice=True)

    def _handoff(self, reason: str, text: str, *, checked: bool = False) -> dict:
        checks = (
            [{"check": "brief_delivery_or_missing_item_checks", "result": "customer_confirmed"}]
            if checked
            else []
        )
        issue = (self.tools.conversation.get("issue_type") or "customer support").replace("_", " ")
        summary = f"{issue.capitalize()}. Customer's latest message: {text}"
        if checked:
            summary += " The customer confirmed completing the brief checks."
        self.tools.connect_to_human(reason, summary, checks)
        return {
            "handed_off": True,
            "pending_check": None,
            "pending_item_name": None,
            "tool_steps": self.tools.steps,
        }

    def _ticket_answer(self, ticket: dict, action: str, *, missed_promise: bool) -> str:
        status = (
            "being reviewed"
            if ticket["status"] == "in_review"
            else ticket["status"].replace("_", " ")
        )
        action_text = {
            "created": "created",
            "reused": "found your existing",
            "reopened": "reopened",
        }.get(action, "found")
        answer = "The recorded delivery/refund promise has been missed. " if missed_promise else ""
        answer += f"I {action_text} ticket {ticket['ticket_number']}. It is {status}."
        deadline = ticket.get("response_due_at")
        if deadline:
            due_at = (
                datetime.fromisoformat(deadline.replace("Z", "+00:00"))
                if isinstance(deadline, str)
                else deadline
            )
            if due_at < datetime.now(UTC):
                answer += (
                    " Its recorded support response deadline has also passed; "
                    "I don't have a new confirmed response time."
                )
            else:
                answer += f" Its recorded support response deadline is {deadline}."
        return answer + " Would you like to wait for an update or connect to a human agent?"

    def act(self, state: WorkflowState) -> dict:
        if state.get("answer"):
            return {}
        plan = Analysis.model_validate(state["plan"])
        order = state.get("order")
        issue = plan.issue_type
        conversation = self.tools.conversation
        existing_issue = conversation.get("issue_type")
        overdue_refund = next(
            (row for row in (order or {}).get("refunds", []) if row["overdue"]), None
        )
        late_shipments = [
            row for row in (order or {}).get("shipments", []) if row["delivery_overdue"]
        ]
        delivery_missed = bool(order and (order["delivery_overdue"] or late_shipments))
        if issue == "other" and conversation.get("ticket_id") and existing_issue:
            issue = existing_issue
        if (
            conversation.get("ticket_id")
            and existing_issue in {"delivery_delay", "refund_delay"}
            and issue == "order_status"
        ):
            issue = existing_issue
        if order and issue in {"order_status", "delivery_delay"} and delivery_missed:
            issue = "delivery_delay"
        if conversation.get("ticket_id") and existing_issue and issue != existing_issue:
            return {
                "answer": (
                    "This chat already covers a different issue. Please start a new chat "
                    "for the other problem so the cases stay clear."
                )
            }
        self.tools.context(str(order["id"]) if order else conversation.get("order_id"), issue)

        choice_offered = self.tools.conversation.get("escalation_choice") in {"offered", "wait"}
        if choice_offered and (plan.refuses_wait or plan.wants_human):
            return self._handoff("customer_requested", state["text"])

        if issue in {"delivered_not_received", "missing_item"} and order:
            if issue == "missing_item":
                target = None
                if plan.item_name:
                    name = re.sub(r"[^a-z0-9]", "", plan.item_name.lower())
                    target = next(
                        (
                            item
                            for item in order["items"]
                            if name
                            and name in re.sub(r"[^a-z0-9]", "", item["title_snapshot"].lower())
                        ),
                        None,
                    )
                if target is None:
                    return {
                        "answer": "Which item is missing? Your order contains "
                        + ", ".join(item["title_snapshot"] for item in order["items"])
                        + ".",
                        "pending_check": "missing_item_name",
                        "pending_item_name": None,
                    }
                parcels = [
                    row
                    for row in order["shipments"]
                    if any(item["order_item_id"] == target["id"] for item in row["items"])
                ]
                if (
                    parcels
                    and all(row["status"] != "delivered" for row in parcels)
                    and not plan.wants_human
                ):
                    delivery_date = (
                        parcels[0]["promised_delivery_at"]
                        or order["promised_delivery_at"]
                        or "not available"
                    )
                    return {
                        "answer": (
                            f"{target['title_snapshot']} is in a separate parcel that is still "
                            f"{parcels[0]['status'].replace('_', ' ')}. "
                            f"Its recorded delivery date is {delivery_date}. "
                            "If an item is missing from an already delivered parcel, "
                            "please tell me which one."
                        ),
                        "pending_check": None,
                        "pending_item_name": None,
                    }
            if plan.checks_confirmed or plan.wants_human:
                return self._handoff(
                    "delivery_dispute" if issue == "delivered_not_received" else "missing_item",
                    state["text"],
                    checked=plan.checks_confirmed,
                )
            question = (
                "Please check the delivery message/time and whether someone at your address "
                "accepted the parcel. Have you already checked these?"
                if issue == "delivered_not_received"
                else "Please check the parcel contents against the order items. Have you confirmed "
                "that the item is missing from this delivered parcel?"
            )
            return {
                "answer": question,
                "pending_check": "delivery_checks"
                if issue == "delivered_not_received"
                else "missing_item_checks",
                "pending_item_name": plan.item_name if issue == "missing_item" else None,
            }

        result = None
        if order and issue == "delivery_delay" and delivery_missed:
            subject = late_shipments[0]["id"] if late_shipments else order["id"]
            result = self.tools.create_support_ticket(
                order,
                issue,
                subject_kind="shipment" if late_shipments else "order",
                subject_id=subject,
                description=state["text"],
            )
        elif order and issue == "refund_delay" and overdue_refund:
            result = self.tools.create_support_ticket(
                order,
                issue,
                subject_kind="refund",
                subject_id=overdue_refund["id"],
                description=state["text"],
            )
        if result:
            ticket = result["ticket"]
            self._offer(order["id"], issue)
            return {
                "answer": self._ticket_answer(ticket, result["action"], missed_promise=True),
                "tool_steps": self.tools.steps,
            }
        if conversation.get("ticket_id") and issue in {"delivery_delay", "refund_delay"}:
            ticket = self.tools.current_ticket()
            if ticket:
                self._offer(self.tools.conversation.get("order_id"), issue)
                return {
                    "answer": self._ticket_answer(ticket, "reused", missed_promise=False),
                    "tool_steps": self.tools.steps,
                }
        if plan.wants_human:
            self._offer(order["id"] if order else conversation.get("order_id"), issue)
            return {
                "answer": (
                    "I can connect you to a human agent. "
                    "Would you like to wait for an update or connect now?"
                )
            }
        return {"tool_steps": self.tools.steps}

    def respond(self, state: WorkflowState) -> dict:
        if state.get("handed_off") or state.get("answer"):
            return {"tool_steps": self.tools.steps}
        passages = state.get("passages", [])
        evidence = {
            "order": state.get("order"),
            "conversation_issue": self.tools.conversation.get("issue_type"),
        }
        if not state.get("order") and not passages:
            self._offer(
                self.tools.conversation.get("order_id"),
                self.tools.conversation.get("issue_type") or "other",
            )
            return {"answer": UNKNOWN, "citations": [], "tool_steps": self.tools.steps}
        result = self.model.answer(state["text"], state["history"], evidence, passages)
        sources = {str(row["chunk_id"]): row for row in passages}
        cited = [sources[key] for key in dict.fromkeys(result.cited_chunk_ids) if key in sources]
        policy_question = state["plan"].get("issue_type") == "policy_question"
        citations_valid = all(key in sources for key in result.cited_chunk_ids)
        supported = result.supported and citations_valid and (not policy_question or bool(cited))
        if not supported:
            self._offer(
                self.tools.conversation.get("order_id"),
                self.tools.conversation.get("issue_type") or "other",
            )
        citations = (
            [
                {key: str(row[key]) for key in ("document_id", "chunk_id", "title", "reference")}
                for row in cited
            ]
            if supported
            else []
        )
        return {
            "answer": result.answer if supported else UNKNOWN,
            "citations": citations,
            "tool_steps": self.tools.steps,
        }

    def graph(self, checkpointer=None):
        builder = StateGraph(WorkflowState)
        for name in ("analyze", "gather", "act", "respond"):
            builder.add_node(name, getattr(self, name))
        builder.add_edge(START, "analyze")
        builder.add_conditional_edges(
            "analyze",
            lambda state: state["plan"]["route"],
            {"conversation": END, "support": "gather"},
        )
        builder.add_edge("gather", "act")
        builder.add_edge("act", "respond")
        builder.add_edge("respond", END)
        return builder.compile(checkpointer=checkpointer)
