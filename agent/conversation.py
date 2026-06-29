# omnis_hermes/agent/conversation.py
import frappe

SESSION_DOCTYPE = "Agent Session"

class Conversation:
    def __init__(self, session_id=None):
        if session_id and frappe.db.exists(SESSION_DOCTYPE, session_id):
            self.doc = frappe.get_doc(SESSION_DOCTYPE, session_id)
        else:
            self.doc = frappe.new_doc(SESSION_DOCTYPE)
            self.doc.user = frappe.session.user
            if session_id:
                self.doc.name = session_id
            self.doc.insert(ignore_permissions=True)
        
        self.session_id = self.doc.name
        self.system_prompt = None  # Keep in memory ONLY

    def get_messages(self):
        """Rebuild the exact list the LLM needs. System prompt + DB rows."""
        messages = []
        
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        for row in self.doc.messages:
            msg = {"role": row.role, "content": row.content or ""}
            
            if row.role == "assistant" and row.tool_calls:
                msg["tool_calls"] = frappe.parse_json(row.tool_calls)
            elif row.role == "tool":
                msg["tool_call_id"] = row.tool_call_id
                msg["name"] = row.tool_name
                
            messages.append(msg)
            
        return messages

    def set_system(self, text):
        self.system_prompt = text

    def add_user_message(self, text):
        self.doc.append("messages", {"role": "user", "content": text})
        self._emit("user", text)

    def add_assistant_message(self, message_obj):
        content = message_obj.get("content") or ""
        tool_calls = message_obj.get("tool_calls")
        
        self.doc.append("messages", {
            "role": "assistant",
            "content": content,
            "tool_calls": frappe.as_json(tool_calls) if tool_calls else None,
        })
        
        if content:
            self._emit("assistant", content)

    def add_tool_result(self, tool_call_id, name, content):
        self.doc.append("messages", {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "tool_name": name,
            "content": content
        })
        self._emit("tool", content, tool_name=name)

    def save(self):
        self.doc.save(ignore_permissions=True)

    def _emit(self, role, content, **kwargs):
        if not content:
            return
        # after_commit=False sends instantly to the UI during the loop
        frappe.publish_realtime(
            event="agent_message",
            message={"session_id": self.session_id, "role": role, "content": content, **kwargs},
            user=frappe.session.user,
            after_commit=False 
        )