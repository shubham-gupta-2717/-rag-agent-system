class ConversationMemory:

    def __init__(self):

        self.history = []

    def add_message(self, role, content):

        self.history.append({
            "role": role,
            "content": content
        })

    def get_context(self):

        formatted = ""

        for message in self.history:

            formatted += (
                f"{message['role']}: "
                f"{message['content']}\n"
            )

        return formatted