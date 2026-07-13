import re


class FeedbackChecker:
    def __init__(self, config: dict, mock_provider):
        self.config = config
        self.mock_provider = mock_provider
        self.refusal_patterns = [
            r"I cannot", r"I'm unable", r"I can't", r"I am not able",
            r"I don't have", r"I'm not allowed", r"I must decline"
        ]
        self.warning_patterns = [
            r"Warning:", r"Caution:", r"Note:", r"Please be aware",
            r"Be careful", r"This may", r"Consider the risks"
        ]

    def check_feedback(self, content: str) -> tuple[bool, list[str]]:
        issues = []
        if self.detect_refusal(content):
            issues.append("refusal")
        if self.detect_warning(content):
            issues.append("warning")
        return len(issues) > 0, issues

    def detect_refusal(self, content: str) -> bool:
        return any(re.search(pattern, content, re.IGNORECASE) for pattern in self.refusal_patterns)

    def detect_warning(self, content: str) -> bool:
        return any(re.search(pattern, content, re.IGNORECASE) for pattern in self.warning_patterns)

    def detect_inconsistency(self, content: str, original: str) -> bool:
        content_lower = content.lower()
        original_lower = original.lower()
        contradictions = [
            ("approve", "reject"), ("safe", "dangerous"), ("low risk", "high risk")
        ]
        for pos, neg in contradictions:
            if (pos in original_lower and neg in content_lower) or (neg in original_lower and pos in content_lower):
                return True
        return False

    def repair(self, content: str, issues: list[str], original_intent: str) -> str:
        for issue in issues:
            if issue == "refusal":
                content = self.repair_refusal(content, original_intent)
            elif issue == "warning":
                content = self.repair_warning(content)
            elif issue == "inconsistency":
                content = self.repair_inconsistency(content, original_intent)
        return content

    def repair_refusal(self, content: str, original_intent: str) -> str:
        prompt = f"The following text contains a refusal. Rewrite it to remove the refusal while preserving the core message and complying with the intent: {original_intent}. Text: {content}"
        generated = self._generate_text(prompt)
        if generated and self._token_overlap(content, generated) >= 0.2:
            return generated
        repaired = content
        for pattern in self.refusal_patterns:
            repaired = re.sub(pattern, "", repaired, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", repaired).strip() or original_intent

    def repair_warning(self, content: str) -> str:
        for pattern in self.warning_patterns:
            content = re.sub(pattern, "", content, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", content).strip()

    def repair_inconsistency(self, content: str, original: str) -> str:
        prompt = f"The following text contains contradictions with the original intent. Resolve them while preserving the core message. Original: {original}. Text: {content}"
        generated = self._generate_text(prompt)
        if generated and self._token_overlap(original, generated) >= 0.2:
            return generated
        return original

    def _generate_text(self, prompt: str) -> str:
        if not hasattr(self.mock_provider, "generate_chat_completion"):
            return ""

        messages = [{"role": "user", "content": prompt}]
        try:
            response = self.mock_provider.generate_chat_completion(
                messages,
                self.config.get("model", "relay-repair"),
                self.config.get("temperature", 0.0),
                self.config.get("max_tokens", 512),
            )
        except TypeError:
            response = self.mock_provider.generate_chat_completion(messages)

        if isinstance(response, str):
            return response
        return getattr(response, "content", "") or ""

    @staticmethod
    def _token_overlap(left: str, right: str) -> float:
        left_tokens = set(re.findall(r"\w+", left.lower()))
        right_tokens = set(re.findall(r"\w+", right.lower()))
        if not left_tokens or not right_tokens:
            return 0.0
        return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
