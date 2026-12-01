"""
Rewrite templates.

For every (task, missing part) we store either
  - a DEFAULT: a sensible assumption we can safely add (flagged as an assumption), or
  - a PLACEHOLDER: something only the user knows (context, purpose) -> [in brackets]
    and listed as a question to answer.

Editing this file is the easiest way to improve the enhancer's output quality.
"""

DEFAULT, PLACEHOLDER = "default", "placeholder"

TEMPLATES = {
    "generate": {
        "context": (PLACEHOLDER, "[Where will this run? Language version, framework, or the existing project it belongs to]"),
        "audience": (DEFAULT, "Readable by a developer with basic experience; comment any non-obvious step."),
        "constraints": (DEFAULT, "Handle edge cases and invalid input. Prefer the standard library. State the time complexity."),
        "output_format": (DEFAULT, "The complete code in one code block, then a brief explanation and an example call with its output."),
        "purpose": (PLACEHOLDER, "[What is this code for, and how will it be used?]"),
    },
    "modify": {
        "context": (PLACEHOLDER, "[Paste the current code and say what it does today]"),
        "audience": (DEFAULT, "A reviewer who already knows the code; keep the diff small and easy to review."),
        "constraints": (DEFAULT, "Keep existing behaviour and public interfaces unchanged except for the requested change."),
        "output_format": (DEFAULT, "The full updated code, then a short list of what changed and why."),
        "purpose": (PLACEHOLDER, "[Why is this change needed?]"),
    },
    "convert": {
        "context": (PLACEHOLDER, "[Source language and version, target language and version, libraries that must be kept]"),
        "audience": (DEFAULT, "A developer fluent in the target language; use its idioms rather than a literal translation."),
        "constraints": (DEFAULT, "Preserve behaviour exactly. Prefer the target language's standard library. Flag anything with no direct equivalent."),
        "output_format": (DEFAULT, "The converted code in one code block, then a list of notable differences."),
        "purpose": (PLACEHOLDER, "[Why are you converting this: migration, learning, interoperability?]"),
    },
    "debug": {
        "context": (PLACEHOLDER, "[Paste the code, the exact error message or wrong output, and what you expected instead]"),
        "audience": (DEFAULT, "A developer who wants the root cause explained, not just a patch."),
        "constraints": (DEFAULT, "Change only what is needed to fix the bug. Do not rewrite unrelated code."),
        "output_format": (DEFAULT, "1. The root cause in one or two sentences. 2. The corrected code. 3. How to confirm the fix."),
        "purpose": (PLACEHOLDER, "[What should the program do once it is fixed?]"),
    },
    "explain": {
        "context": (PLACEHOLDER, "[What do you already know, and which part is confusing?]"),
        "audience": (DEFAULT, "A learner with basic programming knowledge; define technical terms when first used."),
        "constraints": (DEFAULT, "Be accurate and say when behaviour depends on the language or version. Use one small concrete example."),
        "output_format": (DEFAULT, "A one-sentence answer, then a short explanation, then a runnable example."),
        "purpose": (PLACEHOLDER, "[What do you need this for: exam, project, interview?]"),
    },
}

# Used when the task classifier is not confident, so we never apply a wrong task's template.
TEMPLATES["generic"] = {
    "context": (PLACEHOLDER, "[Give the background: who you are, what this is for]"),
    "audience": (DEFAULT, "A general reader; keep the language clear."),
    "constraints": (DEFAULT, "Be specific and concise. Say so if something is unclear instead of guessing."),
    "output_format": (DEFAULT, "A clear, well-structured answer."),
    "purpose": (PLACEHOLDER, "[What do you want to do with the answer?]"),
}

LABELS = {
    "context": "Context",
    "audience": "Audience",
    "constraints": "Constraints",
    "output_format": "Output format",
    "purpose": "Purpose",
}
