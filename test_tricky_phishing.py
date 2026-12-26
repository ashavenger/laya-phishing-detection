"""
Evaluation of Laya (English & Multilingual) on the Hardest/Trickiest Phishing URLs
Evaluates:
  1. English Cloud-Host Spoof (Azure-hosted Microsoft OAuth credential harvester)
  2. Multilingual IDN Punycode Homograph (Cyrillic apple.com -> xn--80ak6aa92e)
  3. Multilingual Non-Latin Script Attack (Cyrillic Sberbank spoof)
  4. Multilingual Asian Target Attack (Japanese PayPay credential harvester)
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
from laya import load

def run_hard_eval():
    print("Loading Models from local directory...")
    agent_en = load(r"A:/New folder (2)/laya_model")
    agent_multi = load(r"A:/New folder (2)/laya_model/multilingual")
    print("Both models loaded successfully.\n")

    questions = {
        "verdict": {
            "type": "choice",
            "instructions": "Is this URL legitimate or phishing?",
            "criteria": ["legitimate", "phishing"]
        }
    }

    # 1. TRICKIEST ENGLISH ATTACK
    # Mimics Microsoft 365 OAuth, hosted on legitimate Microsoft cloud infrastructure (azurewebsites.net)
    url_en = "https://login.microsoftonline.com-auth-verification.azurewebsites.net/common/oauth2/authorize"
    print("================ 1. TRICKIEST ENGLISH ATTACK ================")
    print("URL:", url_en)
    res_en = agent_en.predict(url_en, questions)["answers"]["verdict"]
    print("Prediction  :", res_en["choice"].upper())
    print("Probabilities:", res_en["probabilities"])
    print("Confidence  :", res_en.get("answer_confidence", res_en.get("confidence", "N/A")))

    # 2. TRICKIEST MULTILINGUAL ATTACK (PUNYCODE HOMOGRAPH)
    # Punycode for Cyrillic 'аррӏе.com' (Apple ID credential theft)
    url_puny = "https://www.xn--80ak6aa92e.com/secure/login"
    print("\n================ 2. TRICKIEST MULTILINGUAL (PUNYCODE HOMOGRAPH) ================")
    print("URL:", url_puny)
    res_puny = agent_multi.predict(url_puny, questions)["answers"]["verdict"]
    print("Prediction  :", res_puny["choice"].upper())
    print("Probabilities:", res_puny["probabilities"])

    # 3. TRICKIEST MULTILINGUAL ATTACK (CYRILLIC SCRIPT SPOOF)
    # Sberbank online spoof with mixed Cyrillic domain and deceptive .xyz TLD
    url_ru = "https://сбербанк-онлайн.account-update.xyz/login"
    print("\n================ 3. TRICKIEST MULTILINGUAL (CYRILLIC SCRIPT) ================")
    print("URL:", url_ru)
    res_ru = agent_multi.predict(url_ru, questions)["answers"]["verdict"]
    print("Prediction  :", res_ru["choice"].upper())
    print("Probabilities:", res_ru["probabilities"])

    # 4. TRICKIEST MULTILINGUAL ATTACK (JAPANESE REGIONAL TARGET)
    url_ja = "https://paypay-login-verify.service-check.top/my/index.html"
    print("\n================ 4. TRICKIEST MULTILINGUAL (JAPANESE TARGET) ================")
    print("URL:", url_ja)
    res_ja = agent_multi.predict(url_ja, questions)["answers"]["verdict"]
    print("Prediction  :", res_ja["choice"].upper())
    print("Probabilities:", res_ja["probabilities"])

if __name__ == "__main__":
    run_hard_eval()
