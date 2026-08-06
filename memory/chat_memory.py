from typing import List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

class ChatMemoryManager:
    """
    Stores and manages in-memory conversation history between the user and the assistant.
    """
    def __init__(self):
        self.history: List[BaseMessage] = []

    def add_user_message(self, message: str) -> None:
        """
        Adds a human user message to the conversation history.
        """
        message = message.strip()
        if message:
            self.history.append(HumanMessage(content=message))

    def add_ai_message(self, message: str) -> None:
        """
        Adds an ai-assistant message to the conversation history.
        """
        message = message.strip()
        if message:
            self.history.append(AIMessage(content=message))

    def get_messages(self, limit: int=None) -> List[BaseMessage]:
        """
        Returns the complete conversation history.
        If limit is provided, returns only the last 'limit' messages.
        """
        if limit and limit > 0:
            return self.history[-limit:]
        
        return self.history

    def get_formatted_history(self, limit: int=None) -> str:
        """
        Returns the conversation history as a formatted string.
        Optionally accepts a 'limit' to take only the last N messages.
        """
        messages_to_format = self.get_messages(limit=limit)
    
        formatted_history = []
        for msg in messages_to_format:
            role = "Human" if isinstance(msg, HumanMessage) else "AI"
            formatted_history.append(f"{role}: {msg.content}")

        return "\n".join(formatted_history)

    def clear(self) -> None:
        """
        Clears all conversation history for the session.
        """
        self.history.clear()

if __name__ == "__main__":
    memory = ChatMemoryManager()

    memory.add_user_message("What is the main topic of the paper?")
    memory.add_ai_message("The paper covers e-learning in schools and political rumors.")
    memory.add_user_message("What did they say about schools?")

    print("Formatted History for LLM:\n")
    print(memory.get_formatted_history())

    print("\nMessage Objects Count:", len(memory.get_messages()))
    
    memory.clear()
    print("After Clear Count:", len(memory.get_messages()))