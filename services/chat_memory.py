class ChatMemory:
    """Manages conversational history for context-aware Q&A."""
    def __init__(self):
        self.history = []

    def add_interaction(self, question, answer):
        """Stores a Q&A pair."""
        self.history.append({"question": question, "answer": answer})

    def get_history(self):
        """Returns the full conversation history."""
        return self.history

    def get_context_string(self):
        """Formats the history into a string for model context."""
        context = ""
        for turn in self.history:
            context += f"Question: {turn['question']}\nAnswer: {turn['answer']}\n"
        return context
        
    def clear(self):
        """Clears the chat memory."""
        self.history = []
