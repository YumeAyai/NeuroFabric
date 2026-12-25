"""P3 tool-call / tool-response framing shared by the front circuit tools."""

EXPECTED_SHA = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
SAMPLE = "123456789012*987654321098"


def frame(expr):
    if "<" in expr or ">" in expr or "\n" in expr:
        raise ValueError("expected a single calculator expression")
    return ("<tool_call>\n<function=calc>\n<parameter=expression>\n"
            + expr + "\n</parameter>\n</function>\n</tool_call>")


def call(expr):
    return frame(expr)


def reply(t, value):
    # P3 prints each character and special token separately.
    return [t.token_to_id(x) if x.startswith("<") else t.encode(x, add_special_tokens=False).ids[0]
            for x in ["\n", "<tool_response>", "\n", *value, "\n", "</tool_response>", "\n",
                      "<think>", "\n", "\n", "</think>", "\n", "\n"]]
