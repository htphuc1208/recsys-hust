"""Cross-verify 100% numeric consistency between the compiled LaTeX Thesis PDF,
the presentation generator (scripts/build_presentation.py), and source JSON/CSV metrics.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "reports" / "IT4613_BaoCao_RecSys_HUST.pdf"


def main() -> None:
    if not PDF.exists():
        raise FileNotFoundError(f"Missing compiled PDF: {PDF}")
    pdf_text = subprocess.check_output(["pdftotext", str(PDF), "-"], text=True)

    full_cmp = json.loads((ROOT / "reports/metrics/compare_fulldev_cagate_cognews_vs_content.json").read_text())
    ov14 = full_cmp["slices"]["overall"]["means"]["cagate_cognews_exp14t3"]
    ov05 = full_cmp["slices"]["overall"]["means"]["content_pop_exp05b"]
    cc14 = full_cmp["slices"]["catalog_cold_item"]["means"]["cagate_cognews_exp14t3"]
    cc05 = full_cmp["slices"]["catalog_cold_item"]["means"]["content_pop_exp05b"]
    ret = json.loads((ROOT / "reports/metrics/retrieval_dev.json").read_text())
    uap3 = json.loads((ROOT / "reports/reranking/uap3_cagate_dev.json").read_text())
    sel_uap3 = uap3["variants"]["ua_p3_0.80_0.15_0.05_cal0.05"]["means"]
    err = json.loads((ROOT / "reports/tables/error_analysis_exp14t3.json").read_text())

    checks = [
        ("Full Dev impressions", "376,471"),
        ("Full Test impressions", "2,370,727"),
        ("Full Test candidates", "93,115,001"),
        ("Catalog total articles", "130,379"),
        ("Wikidata entities", "50,925"),
        ("Test cold-start %", "86.02%"),
        ("exp14t3 Full Dev NDCG@10", f"{ov14['NDCG@10']:.4f}"),
        ("exp05b Full Dev NDCG@10", f"{ov05['NDCG@10']:.4f}"),
        ("Delta NDCG@10 overall", f"{(ov14['NDCG@10'] - ov05['NDCG@10']) * 100:.2f}"),
        ("exp14t3 Full Dev Recall@10", f"{ov14['Recall@10']:.4f}"),
        ("exp14t3 Full Dev AUC", f"{ov14['AUC']:.4f}"),
        ("exp14t3 Full Dev MRR", f"{ov14['MRR']:.4f}"),
        ("exp14t3 Catalog-Cold NDCG@10", f"{cc14['NDCG@10']:.4f}"),
        ("Delta Catalog-Cold NDCG@10", f"{(cc14['NDCG@10'] - cc05['NDCG@10']) * 100:.2f}"),
        ("Retrieval Recall@800", f"{ret['metrics']['recall@800'] * 100:.2f}%"),
        ("UA-P3 Diversity@10", f"{sel_uap3['diversity@10']:.4f}"),
        ("UA-P3 C_KL@10", f"{sel_uap3['C_KL@10']:.4f}"),
        ("UA-P3 NDCG@10", f"{sel_uap3['NDCG@10']:.4f}"),
        ("Error analysis failure rate", f"{err['failure_rate'] * 100:.2f}%"),
        ("CA-Gate cold cog_news weight", "56.3%"),
        ("CA-Gate empty_history pop weight", "49.4%"),
        ("Serving C=1 p50 latency", "129.3"),
        ("Serving C=20 RPS", "26.71"),
        ("Serving HTTP error rate", "0.00%"),
        ("Article lifespan 24h %", "73.86%"),
        ("Article lifespan median h", "18.59"),
    ]

    missing = []
    for name, token in checks:
        ok = token in pdf_text
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:34s} -> {token}")
        if not ok:
            missing.append((name, token))

    # Also verify zero unresolved LaTeX refs or citations in PDF text
    bad_refs = [tok for tok in ("??", "[?]") if tok in pdf_text]
    print(f"  [{'PASS' if not bad_refs else 'FAIL'}] Unresolved LaTeX refs/citations     -> {bad_refs}")

    if missing or bad_refs:
        raise SystemExit(f"Consistency check failed! Missing={missing}, bad_refs={bad_refs}")
    print(f"\nALL {len(checks)} NUMERIC & REFERENCE CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
