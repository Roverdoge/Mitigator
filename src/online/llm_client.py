from __future__ import annotations
import json
import http.client
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any
_FENCED_JSON = re.compile('```(?:json)?\\s*(\\{.*\\})\\s*```', re.DOTALL | re.IGNORECASE)

def parse_json_object(text: str) -> dict[str, Any]:
    candidate = text.strip()
    match = _FENCED_JSON.search(candidate)
    if match:
        candidate = match.group(1)
    else:
        start, end = (candidate.find('{'), candidate.rfind('}'))
        if start >= 0 and end > start:
            candidate = candidate[start:end + 1]
    value = json.loads(candidate)
    if not isinstance(value, dict):
        raise ValueError('model response must be a JSON object')
    return value

def _chat_endpoint(base_url: str) -> str:
    base = base_url.rstrip('/')
    if base.endswith('/chat/completions'):
        return base
    return f'{base}/chat/completions'

@dataclass
class CompatibleChatClient:
    api_key: str
    base_url: str
    model: str
    timeout: float = 90.0
    max_retries: int = 3
    thinking: str | None = None

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        payload = {'model': self.model, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}], 'temperature': 0, 'response_format': {'type': 'json_object'}}
        if self.thinking is not None:
            payload['thinking'] = {'type': self.thinking}
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            request = urllib.request.Request(_chat_endpoint(self.base_url), data=body, headers={'Authorization': f'Bearer {self.api_key}', 'Content-Type': 'application/json'}, method='POST')
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    envelope = json.loads(response.read().decode('utf-8'))
                content = envelope['choices'][0]['message']['content']
                return parse_json_object(content)
            except urllib.error.HTTPError as error:
                if error.code not in {408, 409, 429, 500, 502, 503, 504}:
                    raise
                last_error = error
                if attempt + 1 < self.max_retries:
                    time.sleep(2 ** attempt)
            except (urllib.error.URLError, http.client.IncompleteRead, KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as error:
                last_error = error
                if attempt + 1 < self.max_retries:
                    time.sleep(2 ** attempt)
        assert last_error is not None
        raise last_error
