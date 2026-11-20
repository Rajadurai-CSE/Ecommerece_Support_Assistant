"""Exercise the graph's business decisions without an LLM or a network service."""

from copy import deepcopy
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from pydantic import SecretStr, ValidationError
from sqlalchemy import select

from ecommerce_api.ai import model as model_module
from ecommerce_api.ai.model import Analysis, ChatModel, GroundedAnswer, ModelUnavailable
from ecommerce_api.ai.tools import AssistantTools
from ecommerce_api.ai.workflow import UNKNOWN, AssistantWorkflow
from ecommerce_api.commerce.models import Order


class FakeModel:
    def __init__(self, *plans, answer=None):
        self.plans = iter(plans)
        self.result = answer or GroundedAnswer(supported=False, answer="Not supported")
        self.analysis_calls = 0
        self.answer_calls = 0
        self.analysis_inputs = []

    def analyze(self, *_args):
        self.analysis_calls += 1
        self.analysis_inputs.append(deepcopy(_args))
        return next(self.plans).model_copy(deep=True)

    def answer(self, *_args):
        self.answer_calls += 1
        return self.result


class FakeTools:
    """Persist just the support fields needed to check graph transitions."""

    def __init__(self, order, *, passages=None, ticket=None):
        self.order = deepcopy(order)
        self.passages = passages or []
        self.ticket = ticket
        self.steps = []
        self.ticket_calls = []
        self.handoffs = []
        self.context_calls = []
        self.customer_id = str(uuid4())
        self.conversation = {
            "id": str(uuid4()),
            "customer_id": self.customer_id,
            "order_id": order["id"] if order else None,
            "issue_type": ticket["issue_type"] if ticket else None,
            "ticket_id": ticket["id"] if ticket else None,
            "escalation_choice": "not_offered",
            "mode": "ai",
            "version": 1,
        }
        self.session = SimpleNamespace(scalars=lambda _query: SimpleNamespace(all=lambda: []))

    def context(self, order_id, issue_type, *, offer_choice=False):
        if self.conversation["ticket_id"]:
            assert issue_type == self.conversation["issue_type"], "Case issue changed"
            assert order_id == self.conversation["order_id"], "Case order changed"
        self.context_calls.append((order_id, issue_type, offer_choice))
        self.conversation.update(order_id=order_id, issue_type=issue_type)
        self.conversation["version"] += 1
        if offer_choice:
            self.conversation["escalation_choice"] = "offered"
        return self.conversation

    def view_order_details(self, order_id):
        assert order_id == self.order["id"]
        self.steps.append({"tool": "view_order_details"})
        return deepcopy(self.order)

    def fetch_documents(self, query, topic):
        self.steps.append({"tool": "fetch_documents", "query": query, "topic": topic})
        return deepcopy(self.passages)

    def create_support_ticket(self, order, issue_type, **subject):
        self.ticket_calls.append({"order_id": order["id"], "issue_type": issue_type, **subject})
        action = "reused" if self.ticket else "created"
        if self.ticket is None:
            self.ticket = make_ticket(issue_type)
        self.conversation["ticket_id"] = self.ticket["id"]
        self.steps.append({"tool": "create_support_ticket"})
        return {"ticket": self.ticket, "conversation": self.conversation, "action": action}

    def current_ticket(self):
        return self.ticket

    def connect_to_human(self, reason, summary, checks):
        self.handoffs.append({"reason": reason, "summary": summary, "checks": checks})
        self.conversation["mode"] = "waiting_for_human"
        self.steps.append({"tool": "connect_to_human"})
        return self.conversation


def make_order(*, overdue=False, refund=False, split=False):
    item_id, parcel_id = str(uuid4()), str(uuid4())
    return {
        "id": str(uuid4()),
        "order_number": "DEMO-TEST",
        "status": "shipped",
        "delivery_overdue": overdue,
        "promised_delivery_at": "2030-01-01T00:00:00Z",
        "items": [{"id": item_id, "title_snapshot": "Blue T-shirt"}],
        "shipments": [
            {
                "id": parcel_id,
                "status": "in_transit" if split else "delivered",
                "delivery_overdue": overdue,
                "promised_delivery_at": "2030-01-01T00:00:00Z",
                "items": [{"order_item_id": item_id}],
            }
        ],
        "refunds": [{"id": str(uuid4()), "status": "pending", "overdue": True}] if refund else [],
    }


def make_ticket(issue_type="delivery_delay", *, due="2999-01-01T00:00:00Z", status="open"):
    return {
        "id": str(uuid4()),
        "ticket_number": "SUP-TEST",
        "issue_type": issue_type,
        "status": status,
        "response_due_at": due,
    }


def run_turn(workflow, text, previous=None):
    state = {
        "text": text,
        "history": [],
        "answer": None,
        "order": None,
        "passages": [],
        "citations": [],
        "tool_steps": [],
        "handed_off": False,
        "pending_check": (previous or {}).get("pending_check"),
        "pending_item_name": (previous or {}).get("pending_item_name"),
    }
    workflow.tools.steps.clear()
    return workflow.graph().invoke(state)


@pytest.mark.parametrize(
    "message,reply",
    [
        ("Hello!", "Hi! What can I help you with?"),
        ("how are you", "I'm here and ready to help. How can I help you today?"),
        ("Thank you", "You're welcome!"),
        ("ok", "Sure! Let me know if you need anything else."),
        ("What can you do?", "I can check orders and explain store policies."),
        ("hey there, hope you're doing well", "Hi! How can I help?"),
        ("Bye for now", "Goodbye!"),
    ],
)
def test_model_social_reply_ends_graph_before_evidence_actions_or_answer(
    message, reply, monkeypatch
):
    tools = FakeTools(None)
    model = FakeModel(Analysis(route="conversation", direct_response=reply))
    workflow = AssistantWorkflow(tools, model)

    def forbidden_step(_state):
        pytest.fail("A social reply entered the support workflow")

    for step in ("gather", "act", "respond"):
        monkeypatch.setattr(workflow, step, forbidden_step)
    result = run_turn(workflow, message)
    assert result["answer"] == reply
    assert result["citations"] == []
    assert model.analysis_calls == 1 and model.answer_calls == 0
    assert tools.context_calls == tools.steps == []


@pytest.mark.parametrize("pending", [None, "delivery_checks", "missing_item_name"])
def test_social_acknowledgement_preserves_open_case_and_pending_work(pending):
    tools = FakeTools(make_order(overdue=True), ticket=make_ticket())
    tools.conversation["escalation_choice"] = "offered"
    before = deepcopy(tools.conversation)
    model = FakeModel(Analysis(route="conversation", direct_response="You're welcome!"))
    previous = {"pending_check": pending, "pending_item_name": "T-shirt"}
    result = run_turn(AssistantWorkflow(tools, model), "ok thanks", previous)
    assert result["answer"] == "You're welcome!"
    assert tools.conversation == before
    assert result["pending_check"] == pending
    assert result["pending_item_name"] == "T-shirt"
    assert tools.context_calls == tools.ticket_calls == tools.handoffs == tools.steps == []
    context = model.analysis_inputs[0][2]
    assert context["ticket_linked"] and context["order_selected"]
    assert context["pending_check"] == pending
    assert context["pending_item_name"] == "T-shirt"
    assert context["escalation_choice"] == "offered"


def test_greeting_during_troubleshooting_preserves_check_for_next_confirmation():
    tools = FakeTools(make_order())
    workflow = AssistantWorkflow(
        tools,
        FakeModel(
            Analysis(issue_type="delivered_not_received"),
            Analysis(route="conversation", direct_response="Hi again!"),
            Analysis(checks_confirmed=True),
        ),
    )
    first = run_turn(workflow, "My parcel says delivered but it is not here")
    greeting = run_turn(workflow, "Hey again", first)
    assert greeting["pending_check"] == "delivery_checks"
    assert tools.handoffs == []
    result = run_turn(workflow, "Yes, I checked", greeting)
    assert result["handed_off"]
    assert tools.handoffs[0]["checks"][0]["result"] == "customer_confirmed"


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"direct_response": "   "},
        {"direct_response": "Hi", "tools": ["fetch_documents"]},
        {"direct_response": "Hi", "tools": ["create_support_ticket"]},
        {"direct_response": "Hi", "issue_type": "policy_question"},
        {"direct_response": "Hi", "wants_human": True},
        {"direct_response": "Hi", "refuses_wait": True},
        {"direct_response": "Hi", "checks_confirmed": True},
        {"direct_response": "Hi", "order_number": "DEMO-TEST"},
        {"direct_response": "Hi", "document_query": "returns"},
        {"direct_response": "Hi", "document_topic": "returns"},
        {"direct_response": "Hi", "item_name": "T-shirt"},
    ],
)
def test_social_plan_cannot_carry_support_operations(fields):
    with pytest.raises(ValidationError):
        Analysis(route="conversation", **fields)


def test_support_plan_cannot_bypass_evidence_with_a_direct_response():
    with pytest.raises(ValidationError):
        Analysis(issue_type="policy_question", direct_response="All returns are free")


@pytest.mark.parametrize("issue", ["delivery_delay", "refund_delay"])
def test_verified_missed_promise_creates_ticket_before_offering_handoff(issue):
    tools = FakeTools(make_order(overdue=issue == "delivery_delay", refund=issue == "refund_delay"))
    model = FakeModel(Analysis(issue_type=issue, wants_human=True))
    result = run_turn(AssistantWorkflow(tools, model), "Please connect me about the delay")
    assert len(tools.ticket_calls) == 1
    assert tools.ticket_calls[0]["subject_kind"] == (
        "shipment" if issue == "delivery_delay" else "refund"
    )
    assert tools.handoffs == []
    assert tools.conversation["escalation_choice"] == "offered"
    assert "SUP-TEST" in result["answer"]
    assert "It is open" in result["answer"]
    assert "being reviewed" not in result["answer"]
    assert "wait" in result["answer"] and "human" in result["answer"]
    assert model.answer_calls == 0


def test_model_delay_label_cannot_create_ticket_before_verified_deadline():
    tools = FakeTools(make_order())
    model = FakeModel(Analysis(issue_type="delivery_delay"))
    run_turn(AssistantWorkflow(tools, model), "Where is my late parcel?")
    assert tools.ticket_calls == []


@pytest.mark.parametrize("intent", [{"wants_human": True}, {"refuses_wait": True}])
def test_second_insistence_hands_off_same_case_without_another_ticket(intent):
    tools = FakeTools(make_order(overdue=True))
    workflow = AssistantWorkflow(
        tools,
        FakeModel(
            Analysis(issue_type="delivery_delay"),
            Analysis(issue_type="other", **intent),
        ),
    )
    first = run_turn(workflow, "Delivery is overdue")
    result = run_turn(workflow, "No, connect me now", first)
    assert result["handed_off"]
    assert len(tools.handoffs) == len(tools.ticket_calls) == 1
    assert tools.conversation["issue_type"] == "delivery_delay"
    assert tools.conversation["mode"] == "waiting_for_human"


def test_first_generic_human_request_offers_choice_and_second_connects():
    tools = FakeTools(None)
    workflow = AssistantWorkflow(
        tools,
        FakeModel(
            Analysis(wants_human=True),
            Analysis(wants_human=True),
        ),
    )
    first = run_turn(workflow, "I need a person")
    assert "connect now" in first["answer"]
    assert not tools.handoffs
    assert run_turn(workflow, "Connect me", first)["handed_off"]


def test_existing_case_followup_preserves_issue_and_reports_missed_support_deadline():
    tools = FakeTools(make_order(), ticket=make_ticket(due="2000-01-01T00:00:00Z"))
    result = run_turn(
        AssistantWorkflow(tools, FakeModel(Analysis(issue_type="order_status"))),
        "Any update on my order?",
    )
    assert "support response deadline has also passed" in result["answer"]
    assert "new confirmed response time" in result["answer"]
    assert tools.ticket_calls == []
    assert tools.conversation["issue_type"] == "delivery_delay"


def test_existing_refund_case_wins_over_unrelated_late_delivery_on_generic_followup():
    tools = FakeTools(make_order(overdue=True), ticket=make_ticket("refund_delay"))
    result = run_turn(
        AssistantWorkflow(tools, FakeModel(Analysis(issue_type="order_status"))),
        "Any update?",
    )
    assert "SUP-TEST" in result["answer"]
    assert tools.conversation["issue_type"] == "refund_delay"
    assert tools.ticket_calls == []


def test_different_issue_cannot_mutate_linked_case():
    tools = FakeTools(make_order(), ticket=make_ticket())
    result = run_turn(
        AssistantWorkflow(tools, FakeModel(Analysis(issue_type="refund_delay"))),
        "My refund is late",
    )
    assert "new chat" in result["answer"]
    assert tools.context_calls == tools.ticket_calls == []


def test_bare_yes_after_delivery_checks_hands_off_with_confirmed_checks():
    tools = FakeTools(make_order())
    workflow = AssistantWorkflow(
        tools,
        FakeModel(
            Analysis(issue_type="delivered_not_received"),
            Analysis(),
        ),
    )
    first = run_turn(workflow, "It says delivered but I did not receive it")
    assert first["pending_check"] == "delivery_checks"
    result = run_turn(workflow, "yes", first)
    assert result["handed_off"] and result["pending_check"] is None
    assert tools.handoffs[0]["reason"] == "delivery_dispute"
    assert tools.handoffs[0]["checks"][0]["result"] == "customer_confirmed"
    assert "Delivered not received" in tools.handoffs[0]["summary"]


def test_missing_item_name_survives_short_check_confirmation():
    tools = FakeTools(make_order())
    workflow = AssistantWorkflow(
        tools,
        FakeModel(
            Analysis(issue_type="missing_item", item_name="T-shirt"),
            Analysis(),
        ),
    )
    first = run_turn(workflow, "The T-shirt is missing")
    assert first["pending_item_name"] == "T-shirt"
    result = run_turn(workflow, "Yes", first)
    assert result["handed_off"] and result["pending_item_name"] is None
    assert tools.handoffs[0]["reason"] == "missing_item"


def test_missing_item_question_accepts_item_name_on_next_turn():
    tools = FakeTools(make_order())
    workflow = AssistantWorkflow(tools, FakeModel(Analysis(issue_type="missing_item"), Analysis()))
    first = run_turn(workflow, "An item is missing")
    assert first["pending_check"] == "missing_item_name"
    result = run_turn(workflow, "T-shirt", first)
    assert result["pending_check"] == "missing_item_checks"
    assert tools.handoffs == []


def test_item_in_separate_undelivered_parcel_is_explained_before_escalation():
    tools = FakeTools(make_order(split=True))
    result = run_turn(
        AssistantWorkflow(
            tools,
            FakeModel(
                Analysis(issue_type="missing_item", item_name="T-shirt"),
            ),
        ),
        "The T-shirt is missing",
    )
    assert "separate parcel" in result["answer"]
    assert "in transit" in result["answer"]
    assert tools.handoffs == tools.ticket_calls == []


@pytest.mark.parametrize(
    "cited,supported",
    [(["source-1"], True), ([], False), (["invented"], False), (["source-1", "invented"], False)],
)
@pytest.mark.parametrize(
    "message", ["What is the return window?", "Hi, what is the return window?"]
)
def test_policy_answers_require_retrieved_valid_citations(cited, supported, message):
    source = {
        "chunk_id": "source-1",
        "document_id": "doc-1",
        "title": "Returns",
        "reference": "policies/returns.md",
        "text": "Eligible returns: seven days.",
    }
    tools = FakeTools(None, passages=[source])
    model = FakeModel(
        Analysis(issue_type="policy_question"),
        answer=GroundedAnswer(
            supported=True,
            answer="Eligible returns are within seven days.",
            cited_chunk_ids=cited,
        ),
    )
    result = run_turn(AssistantWorkflow(tools, model), message)
    assert tools.steps[0]["tool"] == "fetch_documents"
    assert (result["answer"] != UNKNOWN) is supported
    assert bool(result["citations"]) is supported
    if supported:
        assert result["citations"][0]["reference"] == "policies/returns.md"


def test_ok_after_policy_does_not_fetch_again_or_offer_handoff():
    tools = FakeTools(
        None,
        passages=[
            {
                "chunk_id": "source-1",
                "document_id": "doc-1",
                "title": "Returns",
                "reference": "policies/returns.md",
            }
        ],
    )
    model = FakeModel(
        Analysis(issue_type="policy_question", tools=["fetch_documents"]),
        Analysis(route="conversation", direct_response="Sure! Let me know if you need more help."),
        answer=GroundedAnswer(supported=True, answer="Seven days.", cited_chunk_ids=["source-1"]),
    )
    workflow = AssistantWorkflow(tools, model)
    first = run_turn(workflow, "What is the return policy?")
    before = deepcopy(tools.conversation)
    tools.context_calls.clear()
    result = run_turn(workflow, "ok", first)
    assert result["answer"] != UNKNOWN
    assert result["citations"] == []
    assert tools.steps == tools.context_calls == []
    assert tools.conversation == before
    assert model.analysis_calls == 2 and model.answer_calls == 1


def test_no_retrieved_evidence_returns_unknown_without_answer_call():
    tools, model = FakeTools(None), FakeModel(Analysis(issue_type="policy_question"))
    result = run_turn(AssistantWorkflow(tools, model), "What warranty covers a meteor strike?")
    assert result["answer"] == UNKNOWN
    assert model.answer_calls == 0
    assert tools.conversation["escalation_choice"] == "offered"


def test_tool_rejects_foreign_subject_before_support_side_effect():
    order = make_order(overdue=True)
    tools = AssistantTools(None, None, {"customer_id": str(uuid4())}, str(uuid4()))
    with pytest.raises(ValueError, match="not verified"):
        tools.create_support_ticket(
            order,
            "delivery_delay",
            subject_kind="shipment",
            subject_id=str(uuid4()),
            description="Late",
        )


@pytest.mark.parametrize("issue,subject", [("delivery_delay", "order"), ("refund_delay", "refund")])
def test_tool_rechecks_missed_promise_before_support_side_effect(issue, subject):
    order = make_order(refund=True)
    order["refunds"][0]["overdue"] = False
    subject_id = order["id"] if subject == "order" else order["refunds"][0]["id"]
    tools = AssistantTools(None, None, {"customer_id": str(uuid4())}, str(uuid4()))
    with pytest.raises(ValueError, match="No missed"):
        tools.create_support_ticket(
            order, issue, subject_kind=subject, subject_id=subject_id, description="Late"
        )


def test_operation_keys_are_stable_per_message_and_action():
    tools = AssistantTools(None, None, {}, str(uuid4()))
    assert tools.operation_key("handoff") == tools.operation_key("handoff")
    assert tools.operation_key("handoff") != tools.operation_key("ticket:delivery_delay")


@pytest.fixture
def model_settings():
    return SimpleNamespace(
        google_api_key=SecretStr("fake-test-key"), llm_model="test-model", llm_timeout_seconds=5
    )


def test_provider_json_is_validated_and_usage_is_recorded(monkeypatch, model_settings):
    calls = []

    class Provider:
        def __init__(self, **_options):
            pass

        def invoke(self, messages):
            calls.append(messages)
            return SimpleNamespace(
                content='```json\n{"issue_type":"order_status","tools":["view_order_details"]}\n```',
                usage_metadata={"input_tokens": 12, "output_tokens": 6},
            )

    monkeypatch.setattr(model_module, "ChatGoogleGenerativeAI", Provider)
    model = ChatModel(model_settings)
    result = model.analyze("Where is my parcel?", [], {})
    assert result.tools == ["view_order_details"]
    assert model.usage == {"input_tokens": 12, "output_tokens": 6}
    assert len(calls) == 1


@pytest.mark.parametrize(
    "output",
    [
        "not json",
        '{"tools":["issue_refund"]}',
        '{"issue_type":"other","execute":"something"}',
        '{"route":"conversation"}',
        '{"route":"conversation","direct_response":"Hi","tools":["connect_to_human"]}',
        '{"route":"support","direct_response":"Refund issued"}',
        '{"route":"anything","direct_response":"Hi"}',
    ],
)
def test_provider_cannot_add_unrecognized_tools_or_fields(monkeypatch, model_settings, output):
    class Provider:
        def __init__(self, **_options):
            pass

        def invoke(self, _messages):
            return SimpleNamespace(content=output)

    monkeypatch.setattr(model_module, "ChatGoogleGenerativeAI", Provider)
    with pytest.raises(ModelUnavailable, match="^invalid_model_output$"):
        ChatModel(model_settings).analyze("Issue a refund", [], {})


def test_provider_errors_return_safe_category_without_request_details(monkeypatch, model_settings):
    class Provider:
        def __init__(self, **_options):
            pass

        def invoke(self, _messages):
            raise RuntimeError("429 RESOURCE_EXHAUSTED request with fake-test-key")

    monkeypatch.setattr(model_module, "ChatGoogleGenerativeAI", Provider)
    with pytest.raises(ModelUnavailable, match="^model_rate_limited$") as caught:
        ChatModel(model_settings).analyze("Hello", [], {})
    assert "fake-test-key" not in str(caught.value)


def test_unconfigured_provider_fails_before_network(model_settings):
    model_settings.google_api_key = None
    with pytest.raises(ModelUnavailable, match="^model_not_configured$"):
        ChatModel(model_settings).analyze("Hello", [], {})


def test_order_tool_reads_owned_postgres_source_without_payment_or_address(pg_session):
    order = pg_session.scalar(select(Order).order_by(Order.placed_at).limit(1))
    assert order is not None, "Seed demo orders before running PostgreSQL tests"
    tools = AssistantTools(pg_session, None, {"customer_id": str(order.customer_id)}, str(uuid4()))
    facts = tools.view_order_details(str(order.id))
    assert facts["order_number"] == order.order_number
    assert "shipping_address_snapshot" not in facts
    assert "payment_snapshot" not in facts
    tools.conversation["customer_id"] = str(uuid4())
    with pytest.raises(HTTPException) as caught:
        tools.view_order_details(str(order.id))
    assert caught.value.status_code == 404
