import os
from dotenv import load_dotenv

# Load environment variables from .env in the script directory
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '.env'))

import sys
from langchain_core.messages import HumanMessage
from src.graph import app

def main():
    print("--- AutoStream Social-to-Lead Agent ---")
    print("Type 'quit' or 'exit' to end the session.")
    
    # Check for API Key
    if "GOOGLE_API_KEY" not in os.environ:
        print("\nWARNING: GOOGLE_API_KEY not found. The agent may fail.")
        print("Please ensure GOOGLE_API_KEY is set in your .env file or environment variables.\n")

    # Initial State
    # We initialize the state with empty/default values
    state = {
        "messages": [],
        "current_intent": "",
        "user_name": None,
        "user_email": None,
        "user_platform": None,
        "lead_captured": False
    }

    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ["quit", "exit"]:
                print("Goodbye!")
                break
            
            if not user_input.strip():
                continue
            
            # Append user message to the state's message history
            # Note: We create a new list to avoid mutating the state in place before invoke if needed,
            # but app.invoke deals with it. 
            # However, for a simple manual loop:
            state["messages"].append(HumanMessage(content=user_input))
            
            # Invoke the graph with the current state
            # The graph will process the new message and return the updated state
            result = app.invoke(state)
            
            # Update our local state variable to match the result
            state = result
            
            # Get the last message (response from the agent)
            last_message = state["messages"][-1]
            print(f"Bot: {last_message.content}")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()
