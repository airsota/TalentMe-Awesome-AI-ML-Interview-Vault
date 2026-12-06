#!/usr/bin/env python3
"""Sync TalentMe's interactive curriculum indexes into the GitHub Vault.

Generates searchable bilingual indexes (with formulas, stability checklists,
one-line takeaways, and UTM-tagged deep links back to talentme.airsota.com):
  - ML-KERNELS.md + ML-Kernels/<Part>.md           (105 NumPy/PyTorch drills)
  - THEORY-DERIVATIONS.md + Theory-Derivations/*.md (1,020 theory & math Q&As)
  - DS-PLAYBOOKS.md + DS-Playbooks/*.md             (586 DS guides & cases)
  - SYSTEMS-AND-COMPANIES.md                        (226 registry hubs & specs)

Usage:
  python3 scripts/sync_curriculum_tracks.py
  python3 scripts/sync_curriculum_tracks.py --check
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_ROOT = Path(
    os.environ.get(
        "TALENTME_FRONTEND_ROOT",
        "/home/suiyaoc/TalentMe/website/frontend",
    )
)
REGISTRY_ROOT = Path(
    os.environ.get(
        "TALENTME_REGISTRY_ROOT",
        "/home/suiyaoc/TalentMe/website/registry",
    )
)

SITE = "https://talentme.airsota.com"


def utm_link(path: str, medium: str, content: str = "") -> str:
    base = f"{SITE}{path}?utm_source=github&utm_medium={medium}&utm_campaign=vault"
    return f"{base}&utm_content={content}" if content else base


def clean_line(text: str, limit: int = 160) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text or "")
    text = re.sub(r"\s+", " ", text.replace("|", "\\|")).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def write_if_changed(path: Path, content: str, dry_run: bool) -> bool:
    old = path.read_text(encoding="utf-8") if path.exists() else None
    if old == content:
        return False
    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    print(f"{'would write' if dry_run else 'wrote'}: {path.relative_to(REPO_ROOT)}")
    return True


# --------------------------------------------------------------------------- #
# 1. ML Kernels (science-coding)
# --------------------------------------------------------------------------- #
def load_kernels(frontend: Path) -> Dict[str, List[dict]]:
    data_dir = frontend / "lib" / "science-coding" / "data"
    grouped: Dict[str, List[dict]] = {}
    for path in sorted(data_dir.glob("part*.ts")):
        txt = path.read_text(encoding="utf-8")
        m = re.search(r"=\s*\[", txt)
        if not m:
            continue
        raw = txt[m.end() - 1 : txt.rfind("]") + 1]
        raw = re.sub(r",\s*([\]}])", r"\1", raw)
        items = json.loads(raw)
        if items:
            grouped[path.stem] = items
    return grouped


def sync_kernels(frontend: Path, dry_run: bool) -> int:
    grouped = load_kernels(frontend)
    total = sum(len(v) for v in grouped.values())
    changed = 0

    root_lines = [
        "# 💻 PyTorch & NumPy ML Kernels Catalog",
        "",
        f"**{total} industrial operator implementations** across {len(grouped)} parts — with LaTeX formulas, numerical stability checklists, and runnable boundary assertions.",
        "",
        f"> [🚀 Run all {total} kernels interactively on TalentMe]({utm_link('/tools/science-coding', 'kernels')}) · "
        f"[⚡ Track weak operators in AI Workbench]({utm_link('/dashboard', 'kernels', 'workbench')}) · "
        f"[← Vault Home](README.md)",
        "",
        "| Part | Focus | Kernels | Catalog |",
        "|---|---|:--:|---|",
    ]

    for part_slug, items in grouped.items():
        first = items[0]
        part_label = first.get("partEn") or first.get("partKey") or part_slug
        part_zh = first.get("partZh") or ""
        title_cell = f"{part_label} ({part_zh})" if part_zh else part_label
        root_lines.append(
            f"| `{first.get('partKey', part_slug)}` | {title_cell} | {len(items)} | [Open](ML-Kernels/{part_slug}.md) |"
        )

        p_lines = [
            f"# 💻 {part_label}",
            "",
            f"> **{len(items)} runnable kernels** · [Interactive Runner & Assertions →]({utm_link('/tools/science-coding', 'kernels', part_slug)}) · [← All {total} Kernels](../ML-KERNELS.md)",
            "",
        ]
        for item in items:
            slug = item["slug"]
            url = utm_link(f"/tools/science-coding/{slug}", "kernels", slug)
            comp = item.get("complexity") or {}
            checks = item.get("stabilityChecklistEn") or []
            p_lines.extend(
                [
                    f"## {item['id']}. {item.get('titleEn', slug)} · {item.get('titleZh', '')}",
                    "",
                    f"- **Difficulty:** `{item.get('difficulty', 'Medium')}` · **Time:** `{comp.get('time', '—')}` · **Space:** `{comp.get('space', '—')}`",
                    f"- **Core Summary:** {item.get('summaryEn', '')}",
                    "",
                ]
            )
            if item.get("formulaLatex"):
                p_lines.extend(["$$", item["formulaLatex"], "$$", ""])
            if checks:
                p_lines.append("**Numerical Stability & Edge-Case Checklist:**")
                for chk in checks[:4]:
                    p_lines.append(f"- {chk}")
                p_lines.append("")
            p_lines.extend(
                [
                    "<details>",
                    "<summary>中文核心要点与边界提醒</summary>",
                    "",
                    item.get("summaryZh", ""),
                    "",
                ]
            )
            for chk_zh in (item.get("stabilityChecklistZh") or [])[:4]:
                p_lines.append(f"- {chk_zh}")
            p_lines.extend(
                [
                    "",
                    "</details>",
                    "",
                    f"[Run interactive code, assertions & follow-up Q&A on TalentMe →]({url})",
                    "",
                    "---",
                    "",
                ]
            )
        changed += write_if_changed(
            REPO_ROOT / "ML-Kernels" / f"{part_slug}.md",
            "\n".join(p_lines),
            dry_run,
        )

    root_lines.extend(
        [
            "",
            "---",
            f"Generated by [`scripts/sync_curriculum_tracks.py`](scripts/sync_curriculum_tracks.py) · [← Vault README](README.md)",
            "",
        ]
    )
    changed += write_if_changed(REPO_ROOT / "ML-KERNELS.md", "\n".join(root_lines), dry_run)
    return changed


# --------------------------------------------------------------------------- #
# 2. Theory & Math Derivations (science-depth)
# --------------------------------------------------------------------------- #
def sync_theory(frontend: Path, dry_run: bool) -> int:
    data_dir = frontend / "lib" / "science-depth" / "data"
    files = sorted(data_dir.glob("*.json"), key=lambda p: (int(re.search(r"\d+", p.stem).group()) if re.search(r"\d+", p.stem) else 999, p.stem))
    modules: List[tuple[str, str, str, List[dict]]] = []
    total = 0
    for p in files:
        raw = json.loads(p.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else raw.get("items") or []
        if not items:
            continue
        total += len(items)
        modules.append(
            (
                p.stem,
                items[0].get("moduleTitleEn") or p.stem.upper(),
                items[0].get("moduleTitleZh") or "",
                items,
            )
        )

    changed = 0
    root_lines = [
        "# 📐 AI / ML Theory & Math Derivations Catalog",
        "",
        f"**{total:,} deep theory Q&As** across {len(modules)} modules — proofs, boundary assumptions, failure modes, and interviewer follow-ups.",
        "",
        f"> [📚 Browse full derivations & follow-ups on TalentMe]({utm_link('/tools/science-depth', 'theory')}) · "
        f"[⚡ Open AI Workbench]({utm_link('/dashboard', 'theory', 'workbench')}) · "
        f"[← Vault Home](README.md)",
        "",
        "| Module | Questions | Catalog | Interactive Practice |",
        "|---|:--:|---|---|",
    ]

    for slug, title_en, title_zh, items in modules:
        label = f"{title_en} · {title_zh}" if title_zh else title_en
        root_lines.append(
            f"| **{label}** | {len(items)} | [Open](Theory-Derivations/{slug}.md) | [Browse on TalentMe →]({utm_link('/tools/science-depth', 'theory', slug)}) |"
        )

        m_lines = [
            f"# 📐 {title_en}",
            "",
            f"> **{len(items)} high-frequency interview derivations** · [Interactive Q&A Library →]({utm_link('/tools/science-depth', 'theory', slug)}) · [← All {total:,} Questions](../THEORY-DERIVATIONS.md)",
            "",
            "| ID | Question | Level | One-Line Takeaway | Interactive Answer |",
            "|---|---|:--:|---|---|",
        ]
        for item in items:
            qid = item["id"]
            q_url = utm_link(f"/tools/science-depth/{qid}", "theory", qid)
            takeaway = item.get("oneSentenceEn") or (item.get("keyPointsEn") or [""])[0]
            m_lines.append(
                f"| `{qid}` | {clean_line(item.get('titleEn') or qid, 95)} | "
                f"`{item.get('difficulty', 'Medium')}` | {clean_line(takeaway, 130)} | "
                f"[Full Proof →]({q_url}) |"
            )
        m_lines.extend(["", f"← Back to [Theory Derivations Index](../THEORY-DERIVATIONS.md)", ""])
        changed += write_if_changed(
            REPO_ROOT / "Theory-Derivations" / f"{slug}.md",
            "\n".join(m_lines),
            dry_run,
        )

    root_lines.extend(
        [
            "",
            "---",
            f"Generated by [`scripts/sync_curriculum_tracks.py`](scripts/sync_curriculum_tracks.py) · [← Vault README](README.md)",
            "",
        ]
    )
    changed += write_if_changed(REPO_ROOT / "THEORY-DERIVATIONS.md", "\n".join(root_lines), dry_run)
    return changed


# --------------------------------------------------------------------------- #
# 3. Data Science Playbooks & Question Bank (ds-coach)
# --------------------------------------------------------------------------- #
def sync_ds(frontend: Path, dry_run: bool) -> int:
    ds_dir = frontend / "lib" / "ds-coach" / "data"
    handbook = json.loads((ds_dir / "handbookData.json").read_text(encoding="utf-8"))
    bank = json.loads((ds_dir / "bankData.json").read_text(encoding="utf-8"))
    changed = 0

    hb_lines = [
        "# 📊 DS Playbooks Handbook (Product Sense & A/B Experimentation)",
        "",
        f"**{len(handbook)} structured playbooks** — metric-drop triage trees, sample-size traps, sequential testing, switchbacks, and causal inference.",
        "",
        f"> [Interactive DS Coach →]({utm_link('/tools/ds-coach', 'ds-coach')}) · [← DS Hub](../DS-PLAYBOOKS.md)",
        "",
        "| ID | Module | Topic | Key Takeaway | Full Guide |",
        "|---|---|---|---|---|",
    ]
    for item in handbook:
        iid = item["id"]
        summary = item.get("oneSentenceEn") or (item.get("keyPointsEn") or [""])[0] or item.get("titleEn", "")
        hb_lines.append(
            f"| `{iid}` | `{item.get('module', 'DS')}` | {clean_line(item.get('titleEn') or iid, 85)} | "
            f"{clean_line(summary, 120)} | [Open →]({utm_link(f'/tools/ds-coach/handbook/{iid}', 'ds-handbook', iid)}) |"
        )
    changed += write_if_changed(REPO_ROOT / "DS-Playbooks" / "Handbook.md", "\n".join(hb_lines) + "\n", dry_run)

    bk_lines = [
        "# 🏢 DS Interview Case & Product Question Bank",
        "",
        f"**{len(bank)} real DS interview cases** — metric diagnosis, experimentation edge cases, SQL/product trade-offs, and company prompts.",
        "",
        f"> [Interactive Case Bank →]({utm_link('/tools/ds-coach', 'ds-bank')}) · [← DS Hub](../DS-PLAYBOOKS.md)",
        "",
        "| ID | Source / Type | Product | Prompt | Full Answer |",
        "|---|---|---|---|---|",
    ]
    for item in bank:
        bid = item["id"]
        bk_lines.append(
            f"| `{bid}` | {clean_line(item.get('source', item.get('type', 'DS')), 40)} | "
            f"{clean_line(item.get('product', '—'), 35)} | {clean_line(item.get('title', bid), 115)} | "
            f"[Answer →]({utm_link(f'/tools/ds-coach/bank/{bid}', 'ds-bank', bid)}) |"
        )
    changed += write_if_changed(REPO_ROOT / "DS-Playbooks" / "QuestionBank.md", "\n".join(bk_lines) + "\n", dry_run)

    root_lines = [
        "# 📊 Data Science Playbooks & Company Cases",
        "",
        f"**{len(handbook) + len(bank)} resources** (`{len(handbook)}` experimentation & metric-drop handbooks + `{len(bank)}` company DS interview cases).",
        "",
        f"> [Practice in DS Coach on TalentMe]({utm_link('/tools/ds-coach', 'ds-coach')}) · "
        f"[⚡ Open AI Workbench]({utm_link('/dashboard', 'ds-coach', 'workbench')}) · "
        f"[← Vault Home](README.md)",
        "",
        "| Collection | Count | Repo Catalog | Live Practice |",
        "|---|:--:|---|---|",
        f"| 📘 **DS Methodology & A/B Experimentation Handbook** | {len(handbook)} | [DS-Playbooks/Handbook.md](DS-Playbooks/Handbook.md) | [Browse Handbook →]({utm_link('/tools/ds-coach', 'ds-handbook')}) |",
        f"| 🏢 **Real Company DS Interview Cases** | {len(bank)} | [DS-Playbooks/QuestionBank.md](DS-Playbooks/QuestionBank.md) | [Browse Case Bank →]({utm_link('/tools/ds-coach', 'ds-bank')}) |",
        "",
        "---",
        f"Generated by [`scripts/sync_curriculum_tracks.py`](scripts/sync_curriculum_tracks.py) · [← Vault README](README.md)",
        "",
    ]
    changed += write_if_changed(REPO_ROOT / "DS-PLAYBOOKS.md", "\n".join(root_lines), dry_run)
    return changed


# --------------------------------------------------------------------------- #
# 4. System Architectures & Company Hubs (registry)
# --------------------------------------------------------------------------- #
def load_registry_items(folder: Path) -> List[dict]:
    items = []
    for p in sorted(folder.rglob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, dict) and d.get("id"):
            items.append(d)
    return items


def sync_registry(registry: Path, dry_run: bool) -> int:
    companies = load_registry_items(registry / "hubs" / "companies")
    roles = load_registry_items(registry / "hubs" / "roles")
    l1 = load_registry_items(registry / "l1_patterns")
    l2 = load_registry_items(registry / "l2_industries_scenarios")
    l3 = load_registry_items(registry / "l3_projects")
    total = len(companies) + len(roles) + len(l1) + len(l2) + len(l3)

    lines = [
        "# 🏢 Company Prep Hubs & Production AI System Architectures",
        "",
        f"**{total} architectural blueprints & company prep hubs** — covering `{len(companies)}` AI/tech companies, `{len(roles)}` engineering role profiles, `{len(l1)}` L1 agent/infra patterns, `{len(l2)}` L2 vertical system designs, and `{len(l3)}` L3 end-to-end capstones.",
        "",
        f"> [Explore Full System Registry on TalentMe →]({utm_link('/resources/registry', 'registry')}) · "
        f"[🧭 Role Compass]({utm_link('/tools/compass', 'registry', 'compass')}) · "
        f"[← Vault Home](README.md)",
        "",
    ]

    for heading, items in [
        (f"## 🚀 L3 Production Capstones ({len(l3)})", l3),
        (f"## 🏗️ L2 Industry Architectures & Product Teardowns ({len(l2)})", l2),
        (f"## ⚙️ L1 Core Engineering Patterns ({len(l1)})", l1),
        (f"## 🎯 Target Engineering Role Hubs ({len(roles)})", roles),
    ]:
        lines.extend([heading, "", "| Blueprint | Focus Summary | Interactive Spec |", "|---|---|---|"])
        for it in items:
            iid = it["id"]
            title = it.get("title_en") or it.get("title_zh") or iid
            summary = it.get("summary_en") or it.get("summary_zh") or ""
            lines.append(
                f"| **{clean_line(title, 85)}** | {clean_line(summary, 130)} | [Open Spec →]({utm_link(f'/resources/registry/{iid}', 'registry', iid)}) |"
            )
        lines.append("")

    lines.extend([f"## 🏢 AI & Tech Company Prep Hubs ({len(companies)})", ""])
    company_links = []
    for it in companies:
        iid = it["id"]
        label = (it.get("company_slug") or iid.replace("company-", "")).replace("-", " ").title()
        company_links.append(f"[{label}]({utm_link(f'/resources/registry/{iid}', 'registry-company', iid)})")
    lines.append(" · ".join(company_links))
    lines.extend(
        [
            "",
            "---",
            f"Generated by [`scripts/sync_curriculum_tracks.py`](scripts/sync_curriculum_tracks.py) · [← Vault README](README.md)",
            "",
        ]
    )
    return int(write_if_changed(REPO_ROOT / "SYSTEMS-AND-COMPANIES.md", "\n".join(lines), dry_run))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend", type=Path, default=FRONTEND_ROOT)
    parser.add_argument("--registry", type=Path, default=REGISTRY_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    dry_run = args.dry_run or args.check
    changed = 0
    changed += sync_kernels(args.frontend, dry_run)
    changed += sync_theory(args.frontend, dry_run)
    changed += sync_ds(args.frontend, dry_run)
    changed += sync_registry(args.registry, dry_run)

    print(f"\ncurriculum tracks files changed: {changed}")
    if args.check and changed:
        print("check failed: curriculum track indexes out of sync.")
        return 1
    if args.check:
        print("check passed: curriculum track indexes up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
