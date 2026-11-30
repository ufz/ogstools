---
orphan: true
---

# Changelog

This directory contains short Markdown "news fragments" that Towncrier collects into the next [release notes](../releases/index.md).

Write for OGSTools users rather than describing internal changes that only concern developers.

Make sure to use full sentences in the past or present tense and use punctuation.

Name each file `<MERGE REQUEST>.<TYPE>.md`, where `<MERGE REQUEST>` is the merge request number and `<TYPE>` is one of:

- `breaking`: A change that is not backwards compatible and requires users to change code.
- `feature`: New features or behaviour.
- `bugfix`: A bug fix.
- `doc`: A documentation improvement, such as rewording a section or adding missing documentation.
- `deprecation`: A feature deprecation.
- `removal`: A feature removal.
- `infra`: An infrastructure change.
- `doc_new`: A new example.
- `doc_updated`: An updated example.

For example, `123.feature.md` could contain:

```markdown
The `my_new_feature` option is now available for `MyClass.my_method`.
To use it, write `instance.my_method(my_new_feature=True)`.
```

Use single backticks for inline code.

If you are unsure which fragment type to use, ask in your merge request.

Install Towncrier and preview the release notes with:

```shell
python -m pip install towncrier
towncrier build --draft --version 0.x
```

The draft command leaves the release notes and fragments unchanged.

> **Note:** This README was adapted from the NumPy and pytest changelog READMEs under the terms of the MIT licence.
