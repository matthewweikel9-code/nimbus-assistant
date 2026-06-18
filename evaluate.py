import requests
from eval_set import EVAL

passed = 0
for item in EVAL:
    reply = requests.post(
        "http://localhost:8000/chat",
        json={"message": item["q"]}
    ).json()["reply"].lower()
    ok = item["expect"].lower() in reply
    if ok:
        passed += 1
    print(("PASS" if ok else "FAIL"), "—", item["q"])

print(f"\nScore: {passed}/{len(EVAL)}")