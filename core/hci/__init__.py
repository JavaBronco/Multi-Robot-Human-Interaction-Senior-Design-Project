"""Unified HCI layer: the same controller drives a robot or an NPC agent."""

from core.hci.controller import HCIController, HCIResponse
from core.hci.qa import LocalVLMQA, MockQA, QAContext, StepRecord, make_qa

__all__ = [
    "HCIController",
    "HCIResponse",
    "LocalVLMQA",
    "MockQA",
    "QAContext",
    "StepRecord",
    "make_qa",
]
