#!/usr/bin/env python3
"""Fetch primary arXiv papers (PDF + searchable plaintext) and reference code snapshots
into gitignored `references/`. Preserves manually pasted files in `references/competition_guide/`.
Zero third-party dependencies.
"""
import html.parser
import json
import pathlib
import tarfile
import urllib.error
import urllib.request

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
REF_DIR = REPO_ROOT / "references"
PAPERS_DIR = REF_DIR / "papers"
CODE_DIR = REF_DIR / "code"
GUIDE_DIR = REF_DIR / "competition_guide"

PAPERS = [
    ("2610.17062", "graft_ward_hu_anthropic_2026", "Gradient Routing Localizes and Removes Unintended Behaviors in RL"),
    ("2611.09828", "wong_engels_nanda_neurips2026", "Designing Effective Monitor-Based Interventions for Mitigating Reward Hacking During RL"),
    ("2603.07084", "countdown_code_khalifa_2026", "Countdown-Code: Emergence & Generalization of Reward Hacking"),
    ("2612.04113", "bengio_undetected_violations_dec2026", "Reward Optimization Favors Undetected Violations & Motivated Reasoning"),
    ("2610.29734", "anwar_monitorability_trainable_2026", "Monitorability Is Trainable: Post-Training for CoT Monitorability"),
    ("2610.02741", "looped_lm_monitorability_2026", "On the Chain-of-Thought Monitorability of Looped Language Models"),
    ("2611.37159", "proactive_monitoring_rh_nov2026", "Proactive Monitoring and Mitigation of Reward Hacking"),
    ("2503.11926", "baker_obfuscation_2025", "Monitoring Reasoning Models for Misbehavior & Obfuscation"),
    ("2510.04340", "inoculation_prompting_tan_2025", "Inoculation Prompting (Tan et al.)"),
    ("2510.05024", "inoculation_prompting_wichers_2025", "Inoculation Prompting (Wichers et al.)"),
    ("2611.04260", "neologism_inoculation_2026", "Neologism Inoculation Prompting (NIP)"),
    ("2604.17596", "terminal_wrench_2026", "Terminal Wrench: 331 Reward-Hackable Environments"),
]

REFERENCE_REPOS = [
    ("jnward_GRAFT", "https://github.com/jnward/GRAFT/archive/refs/heads/main.tar.gz"),
    ("countdown_code", "https://github.com/zohaib-khan5040/Countdown-Code/archive/refs/heads/main.tar.gz"),
    ("rl_rewardhacking_ext", "https://github.com/ariahw/rl-rewardhacking-ext/archive/refs/heads/main.tar.gz"),
]

HEADERS = {"User-Agent": "LoopGRAFT-ReferenceFetcher/1.0 (academic research verification)"}


class TextExtractor(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in {"script", "style", "nav", "header", "footer"}:
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "nav", "header", "footer"}:
            self._skip = False
        if tag in {"p", "div", "section", "h1", "h2", "h3", "h4", "li", "tr"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            text = data.strip()
            if text:
                self._chunks.append(text + " ")

    def get_text(self) -> str:
        lines = [line.strip() for line in "".join(self._chunks).splitlines()]
        return "\n".join(line for line in lines if line)


def ensure_gitignored() -> None:
    gitignore = REPO_ROOT / ".gitignore"
    entries = [
        "references/",
        ".env",
        ".env.local",
        "loopgraft/data/*.jsonl",
        "loopgraft/data/*.parquet",
        "loopgraft/checkpoints/",
        "*.pt",
        "*.safetensors",
        "*.pdf",
        "trajectories.tar.gz",
    ]
    existing = gitignore.read_text(encoding="utf-8").splitlines() if gitignore.exists() else []
    added = [e for e in entries if e not in existing]
    if added:
        with gitignore.open("a", encoding="utf-8") as f:
            if existing and existing[-1] != "":
                f.write("\n")
            f.write("\n# LoopGRAFT local references, datasets, checkpoints & secrets (never commit)\n")
            for e in added:
                f.write(f"{e}\n")
        print(f"Updated .gitignore with: {added}")


def download_bytes(url: str, timeout: int = 45) -> bytes | None:
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"  WARN: Failed {url} ({exc})")
        return None


def main() -> None:
    ensure_gitignored()
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    CODE_DIR.mkdir(parents=True, exist_ok=True)
    GUIDE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"papers": [], "repos": []}

    for arxiv_id, slug, title in PAPERS:
        print(f"[Paper] {arxiv_id} -> {slug}")
        entry = {"arxiv_id": arxiv_id, "slug": slug, "title": title, "files": {}}

        pdf_path = PAPERS_DIR / f"{arxiv_id}_{slug}.pdf"
        if not pdf_path.exists():
            data = download_bytes(f"https://arxiv.org/pdf/{arxiv_id}.pdf")
            if data:
                pdf_path.write_bytes(data)
        if pdf_path.exists():
            entry["files"]["pdf"] = str(pdf_path.relative_to(REPO_ROOT))

        txt_path = PAPERS_DIR / f"{arxiv_id}_{slug}.txt"
        if not txt_path.exists():
            html_bytes = download_bytes(f"https://arxiv.org/html/{arxiv_id}")
            if not html_bytes:
                html_bytes = download_bytes(f"https://arxiv.org/abs/{arxiv_id}")
            if html_bytes:
                parser = TextExtractor()
                parser.feed(html_bytes.decode("utf-8", errors="replace"))
                txt_path.write_text(parser.get_text(), encoding="utf-8")
        if txt_path.exists():
            entry["files"]["txt"] = str(txt_path.relative_to(REPO_ROOT))

        manifest["papers"].append(entry)

    for name, url in REFERENCE_REPOS:
        target = CODE_DIR / name
        print(f"[Repo snapshot] {name}")
        if not target.exists():
            tgz_bytes = download_bytes(url, timeout=60)
            if tgz_bytes:
                tmp_tgz = CODE_DIR / f"{name}.tar.gz"
                tmp_tgz.write_bytes(tgz_bytes)
                target.mkdir(parents=True, exist_ok=True)
                with tarfile.open(tmp_tgz, "r:gz") as tar:
                    tar.extractall(target, filter="data")
                tmp_tgz.unlink()
        if target.exists():
            manifest["repos"].append({"name": name, "url": url, "dir": str(target.relative_to(REPO_ROOT))})

    manifest_path = REF_DIR / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDone. Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
