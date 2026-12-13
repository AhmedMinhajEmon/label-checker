# Label Checker

A learning project: a tool that checks the labels of handmade soap, skincare and cosmetic
products against US FDA labeling rules (net quantity, ingredient names, business address,
drug claims), built step by step from a plain text check to photos, evals and code rules.

**Not legal advice.** It helps a maker spot likely problems before printing a label.

## Run it

```bash
uv sync
cp .env.example .env        # then add your ANTHROPIC_API_KEY
uv run python -m app        # check one label
uv run pytest               # free tests, no API calls
```

The eval datasets and real label examples used during development are kept private: they
quote real shops' labels.
