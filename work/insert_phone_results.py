"""Splice the rendered phone-stage tables into RUN_STATUS.md, idempotently.

The tables themselves come from work/render_phone_status.py, which only formats the
CSV/JSON that scripts/34_summarize_phone.py wrote. This script only does the insertion,
so re-running it after a re-decode replaces the section instead of duplicating it.

    python work/insert_phone_results.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "RUN_STATUS.md"
START = "<!-- phone-results:start -->"
END = "<!-- phone-results:end -->"

INTRO = """### Phone-stage test results (frozen protocol)

Both recognizers were run once over the frozen 27-language test selection with the same
shipped audio, manifests and scoring file. The tables below are copied from
`summary_<model>.csv`, `group_summary_<model>.csv`, `correlations_<model>.json` and
`validation_<model>.json`; nothing is retyped or rounded further.

Read them as **class-level PER** (Levenshtein over BR/RF/V/C) and **recall-like** category
values (correct / (correct + substituted + deleted) reference tokens), not exact-phone
accuracy and not precision. "BR accuracy 0.0000" means no reference voiced-aspirated token
was emitted as a breathy token, not that breathiness is inaudible; see the Hard limits note
on how each recognizer writes aspiration. Category rows exist only where the reference has
that token class, so control languages show "-" rather than 0.

Correlations: only the overall-inventory analysis has >=25 languages and is confirmatory.
The retroflex (15 languages) and breathy (12) analyses are pre-declared descriptive and
must not be quoted as hypothesis tests; with 15/12 units a single language moves rho.
"""


def headlines():
    """Quote the generated group/correlation files without inventing any number."""
    lines = ["At a glance (values copied from the files):", ""]
    for model in ("zipa_large", "allosaurus"):
        groups = pd.read_csv(ROOT / "results" / "phone_stage" / f"group_summary_{model}.csv")
        parts = []
        for row in groups.itertuples():
            br = f"BR {row.br_pooled:.4f}" if row.br_n_languages_scored else "BR n/a"
            parts.append(f"{row.group} class PER {row.per_pooled:.4f} (n={row.n_languages}; {br})")
        corr = json.loads((ROOT / "results" / "phone_stage" /
                           f"correlations_{model}.json").read_text("utf-8"))
        overall = corr["overall_inventory"]
        rf = corr["retroflex"]
        lines.append(
            f"- **{model}**: " + "; ".join(parts) + ". Overall inventory vs class PER: "
            f"rho {overall['rho']} (p {overall['p']:.3g}, n={overall['n_languages']}, "
            f"confirmatory). Retroflex inventory vs RF recall: rho {rf['rho']} "
            f"(p {rf['p']:.3g}, n={rf['n_languages']}, descriptive only).")
    return "\n".join(lines)


def main():
    blocks = []
    for model in ("zipa_large", "allosaurus"):
        path = ROOT / "work" / f"status_block_{model}.md"
        if not path.exists():
            raise SystemExit(f"missing {path}; run work/render_phone_status.py --model {model}")
        blocks.append(path.read_text("utf-8").strip())

    section = (START + "\n" + INTRO + "\n" + headlines() + "\n\n"
               + "\n\n".join(blocks) + "\n\n" + END + "\n")
    text = STATUS.read_text("utf-8")
    if START in text and END in text:
        head = text.split(START)[0]
        tail = text.split(END, 1)[1]
        new = head + section + tail
    else:
        marker = "## Hard limits"
        if marker not in text:
            raise SystemExit("cannot find '## Hard limits' marker")
        head, tail = text.split(marker, 1)
        new = head.rstrip() + "\n\n" + section + "\n" + marker + tail
    STATUS.write_text(new, encoding="utf-8")
    print(f"wrote {STATUS.relative_to(ROOT)} ({len(section.splitlines())} lines in section)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
