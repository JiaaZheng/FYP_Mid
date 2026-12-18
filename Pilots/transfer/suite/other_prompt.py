"""Negative control. Assign the next task's instruction to each fixed scene and judge."""
from tasks import PROMPTS
from run_transfer import main

if __name__ == "__main__":
    original = list(PROMPTS.values())
    for name, text in zip(list(PROMPTS), original[1:]+original[:1], strict=True):
        PROMPTS[name] = text
    main()
