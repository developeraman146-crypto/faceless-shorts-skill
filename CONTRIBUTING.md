# Contributing

The ladder, in order:

1. **PITFALLS entry first.** Hit a rendering trap? Add it to
   PITFALLS.md with the frame or error that proves it. That is
   the most valuable contribution here.
2. **Example episode.** A real episode.json that passes the
   validator, with sources a reader can re-open.
3. **Code PRs.** Include validator tests for the behaviour you
   change and confirm the demo still renders:
   `python -m unittest discover -s tests` and
   `python scripts/demo.py`.

Declined on sight, however well written:

- PRs adding cloud, API-key or Node dependencies. The $0 local
  promise is the product.
- A fact-check skip flag, under any name.
- Stock footage, auto-upload, or a GUI. See the not-in-v1 list
  in the README.

Keep claims literally true: if the code does not do it yet, the
README must not say it does.
