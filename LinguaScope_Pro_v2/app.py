"""
LinguaScope Pro v2: Unified CLI & Interactive API Suite.
Features:
1. Calibrated 106-Language Identification + Selective Abstention
2. Word-Level Code-Switching & Span Segmentation (Hinglish, Turkish-German, Frisian-Dutch)
3. Hybrid Fuzzy Translation Memory
4. Multilingual Scam Shield + Homoglyph Phishing Detector
5. Batch Text/CSV Auditor
"""

import json
import sys
from lid_model import LIDModelV2
from codemix import CodeMixAnalyzer
from scam_shield import check_message


def demo():
    samples = [
        "Kal meeting 5 baje hai, please time pe aana!",
        "Dear customer, your SBI account will be blocked today. Update KYC at http://sbi-kyc.xyz immediately!",
        "हमनी के भोजपुरी भाषा बहुत मीठ बा।",
        "Em ben hep DVD baktim ondan sonra Vokabel habe ich gelernt."
    ]
    print("=== LinguaScope Pro v2 Diagnostic Suite ===")
    for s in samples:
        scam = check_message(s)
        print(f"\nText: {s}")
        print(f"Scam Shield: {scam['level']} (Score: {scam['score']}/100)")
        for r in scam["reasons"]:
            print(f"  - [{r['points']} pts] {r['reason']}")


if __name__ == "__main__":
    demo()
