import operator
from typing import Annotated, TypedDict 
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    # 'messages' stores the conversation history. 
    # 'operator.add' ensures new messages are appended rather than overwriting old ones.
    messages: Annotated[list[BaseMessage], operator.add]
    
    # Tracks the current classification of the user's intent
    current_intent: str 
    
    # Lead Capture Slots [cite: 46-49]
    user_name: str | None
    user_email: str | None
    user_platform: str | None
    
    # Flag to ensure tool is called only once
    lead_captured: bool
