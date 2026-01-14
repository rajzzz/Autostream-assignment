from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage
from src.state import AgentState
from src.tools import mock_lead_capture
from src.rag import get_vector_store
import json

# Initialize Gemini 2.0 Flash Lite
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-lite", temperature=0)

def generate_greeting_node(state: AgentState):
    """
    Generates a polite greeting response.
    """
    return {"messages": [SystemMessage(content="Hello! How can I help you with AutoStream today? I can answer questions about our plans or help you sign up.")]}

def intent_classifier_node(state: AgentState):
    """
    Analyzes the last user message to determine intent.
    Categories: 'greeting', 'inquiry', 'high_intent'.
    """
    last_message = state["messages"][-1].content
    
    prompt = f"""
    Classify the following user message into exactly one of these categories:
    1. 'greeting' (e.g., Hi, Hello)
    2. 'inquiry' (Questions about pricing, features, policies)
    3. 'high_intent' (Desire to buy, sign up, try Pro plan, or providing name/email/platform info)
    
    User Message: "{last_message}"
    
    Return ONLY the category name.
    """
    response = llm.invoke(prompt)
    intent = response.content.strip().lower()
    
    # Fallback normalization
    if "greeting" in intent: return {"current_intent": "greeting"}
    if "inquiry" in intent: return {"current_intent": "inquiry"}
    return {"current_intent": "high_intent"}

def lead_capture_node(state: AgentState):
    """
    Manages the slot-filling loop.
    1. Extracts information from the latest message.
    2. Checks what is missing.
    3. Asks for the next missing piece.
    """
    last_message = state["messages"][-1].content
    
    # 1. Extraction Step
    extraction_prompt = f"""
    Extract the following information from the user's message:
    - Name (user_name)
    - Email (user_email)
    - Platform (user_platform)
    
    User Message: "{last_message}"
    
    Return the result as a JSON object with keys: "user_name", "user_email", "user_platform".
    If a field is not found, set it to null.
    Do NOT return markdown code blocks, just the JSON string.
    """
    
    response = llm.invoke(extraction_prompt)
    content = response.content.strip()
    if content.startswith("```json"):
        content = content[7:-3]
    elif content.startswith("```"):
        content = content[3:-3]
        
    try:
        extracted_data = json.loads(content)
    except json.JSONDecodeError:
        extracted_data = {}

    # Update state variables if we found new info
    updates = {}
    if extracted_data.get("user_name") and not state.get("user_name"):
        updates["user_name"] = extracted_data["user_name"]
    if extracted_data.get("user_email") and not state.get("user_email"):
        updates["user_email"] = extracted_data["user_email"]
    if extracted_data.get("user_platform") and not state.get("user_platform"):
        updates["user_platform"] = extracted_data["user_platform"]

    # Apply updates to temporary state to check for missing slots
    current_name = state.get("user_name") or updates.get("user_name")
    current_email = state.get("user_email") or updates.get("user_email")
    current_platform = state.get("user_platform") or updates.get("user_platform")
    
    # 2. Check Slots & Ask Questions
    messages = []
    if not current_name:
        messages = [SystemMessage(content="Could you please share your name?")]
    elif not current_email:
        messages = [SystemMessage(content=f"Thanks {current_name}. What is your email address?")]
    elif not current_platform:
        messages = [SystemMessage(content="Which platform do you create content for? (e.g., YouTube, Instagram)")]
    else:
        # All slots filled
        updates["lead_captured"] = True
        return updates

    # If we are asking a question, return the question and any updates
    updates["messages"] = messages
    return updates

def tool_execution_node(state: AgentState):
    """
    Executes the mock tool only when slots are full.
    """
    mock_lead_capture(
        state["user_name"], 
        state["user_email"], 
        state["user_platform"]
    )
    return {
        "messages": [SystemMessage(content="Thank you! Your details have been registered.")],
        "lead_captured": True
    }

def rag_node(state):
    """
    The RAG Node for LangGraph.
    1. Retrieves context based on the user's last message.
    2. Generates an answer using the LLM.
    """
    # 1. Get the user's query
    last_message = state["messages"][-1].content
    
    # 2. Retrieve relevant documents
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 2}) # Retrieve top 2 matches
    docs = retriever.invoke(last_message)
    
    # 3. Format Context
    context_text = "\n\n".join([doc.page_content for doc in docs])
    
    # 4. Generate Answer
    # We reuse the global 'llm' instance
    
    prompt = f"""
    You are a helpful support agent for AutoStream. 
    Answer the user's question strictly based on the following context.
    If the answer is not in the context, say you don't know.
    
    Context:
    {context_text}
    
    User Question: {last_message}
    """
    
    response = llm.invoke(prompt)
    
    # 5. Return update to state
    return {"messages": [response]}
