"""
Exact API Test for Laya English (NandhaKishorM/laya)
Signature: router.predict(state, questions)
Returns: result["answers"][question_key]["choice"]
"""

from laya import Router

def test_laya_exact_api():
    print("Initializing Laya Router...")
    router = Router()
    print("Router initialized.\n")

    # 1. State: The target URL
    phish_state = "https://secure-login-wellsfargo-verify.account-update.xyz/auth/login"
    benign_state = "https://www.wellsfargo.com/login"

    # 2. Questions with typed 'choice'
    questions = {
        "verdict": {
            "type": "choice",
            "instructions": "Determine whether this URL represents a legitimate website or a deceptive phishing attack.",
            "criteria": {
                "phishing": "Deceptive brand impersonation, fake login portal, credential theft, or malicious host.",
                "legitimate": "Authentic, safe enterprise or consumer website."
            }
        }
    }

    # Evaluate Phishing
    print(f"Testing State: {phish_state}")
    res_phish = router.predict(phish_state, questions)
    phish_decision = res_phish["answers"]["verdict"]["choice"]
    print(f"Result Choice: {phish_decision.upper()}\n")

    # Evaluate Benign
    print(f"Testing State: {benign_state}")
    res_benign = router.predict(benign_state, questions)
    benign_decision = res_benign["answers"]["verdict"]["choice"]
    print(f"Result Choice: {benign_decision.upper()}\n")

if __name__ == "__main__":
    test_laya_exact_api()
