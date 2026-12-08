import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'terminal'), str(ROOT / 'notes/qwen4-tokenizer')]
from serve.frontend import ChatTemplate, openai_to_messages
from encoding_qwen4 import Qwen4ChatEncoder


class Q4ChatTest(unittest.TestCase):
    def test_reasoning_efforts(self):
        template = ChatTemplate(ROOT / 'notes/qwen4-tokenizer/chat_template.jinja')
        messages = [{'role': 'system', 'content': 'Be concise.'},
                    {'role': 'user', 'content': 'こんにちは'}]
        for effort in ('off', 'low', 'high', 'xhigh'):
            with self.subTest(effort=effort):
                kw = dict(add_generation_prompt=True, reasoning_effort=effort)
                self.assertEqual(template.render(messages, **kw),
                                 Qwen4ChatEncoder(None).render_string(messages, **kw))

    def test_openai_conversation(self):
        template = ChatTemplate(ROOT / 'notes/qwen4-tokenizer/chat_template.jinja')
        request = {'messages': [{'role': 'user', 'content': 'Weather?'},
                    {'role': 'assistant', 'tool_calls': [{'id': 'one', 'type': 'function',
                        'function': {'name': 'weather', 'arguments': '{"city":"東京"}'}}]},
                    {'role': 'tool', 'tool_call_id': 'one', 'content': 'Sunny'}],
                   'tools': [{'type': 'function', 'function': {'name': 'weather',
                       'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}}}}],
                   'reasoning_effort': 'low'}
        messages, tools, kwargs = openai_to_messages(request)
        self.assertEqual(template.render(messages, tools=tools, **kwargs),
                         Qwen4ChatEncoder(None).render_string(messages, tools=tools, add_generation_prompt=True, **kwargs))

    def test_tools_conversation(self):
        template = ChatTemplate(ROOT / 'notes/qwen4-tokenizer/chat_template.jinja')
        messages = [{'role': 'user', 'content': 'What is the weather in Tokyo?'},
                    {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'call1', 'type': 'function',
                       'function': {'name': 'weather', 'arguments': {'city': 'Tokyo'}}}]},
                    {'role': 'tool', 'tool_call_id': 'call1', 'content': 'Sunny'}]
        tools = [{'type': 'function', 'function': {'name': 'weather', 'description': 'Weather',
                  'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}}}}]
        kw = dict(add_generation_prompt=True, reasoning_effort='high')
        self.assertEqual(template.render(messages, tools=tools, **kw),
                         Qwen4ChatEncoder(None).render_string(messages, tools=tools, **kw))


if __name__ == '__main__':
    unittest.main()
